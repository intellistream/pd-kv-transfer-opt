import math
import random
import unittest

from policy import choose


class PolicyTest(unittest.TestCase):
    def choose(self, policy, total=16, hit=12, **kw):
        args = dict(bytes_per_block=1, local_bytes_per_s=2, remote_bytes_per_s=6,
                    now=0, local_available=0, remote_available_at=0,
                    p_ready_at=0, remote_available=True)
        args.update(kw)
        return choose(policy, total, hit, **args)

    def test_named_policies(self):
        self.assertEqual(self.choose("remote-only").local_blocks, 0)
        self.assertEqual(self.choose("local-first").local_blocks, 12)
        self.assertEqual(self.choose("bandwidth-aware").local_blocks, 4)

    def test_remote_coverage_is_required(self):
        with self.assertRaises(ValueError):
            self.choose("remote-only", remote_available=False)
        with self.assertRaises(ValueError):
            self.choose("bandwidth-aware", remote_available=False)
        self.assertEqual(self.choose("bandwidth-aware", hit=16,
                                     remote_available=False).local_blocks, 16)

    def test_matches_exhaustive_minimax_including_queued_paths(self):
        rng = random.Random(17)
        for _ in range(1000):
            total = rng.randint(1, 60)
            hit = rng.randint(0, total)
            lh, rr = rng.uniform(.2, 20), rng.uniform(.2, 20)
            hq, rq, pq = (rng.uniform(0, 30) for _ in range(3))
            result = self.choose("bandwidth-aware", total, hit,
                                 local_bytes_per_s=lh, remote_bytes_per_s=rr,
                                 local_available=hq, remote_available_at=rq, p_ready_at=pq)
            def finish(n):
                return max(hq + n / lh if n else 0,
                           max(rq, pq) + (total - n) / rr if n < total else 0)
            self.assertTrue(math.isclose(max(result.local_finish, result.remote_finish),
                                         min(finish(x) for x in range(hit + 1)),
                                         rel_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
