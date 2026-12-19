"""CPU tests for the two-archive comparison."""
import unittest

import completion as c


class CompletionTest(unittest.TestCase):
    def test_rate_requires_complete_window(self):
        self.assertIsNone(c.rate(27, 186, 600, 120, False))
        self.assertIsNone(c.rate(1, 720.01, 600, 120, True))
        self.assertEqual(c.rate(72, 720, 600, 120, True)["requests_per_s"], 0.1)

    def test_repeated_wait(self):
        items = [(4, c.READY), (2, c.READY), (3, c.WAIT), (1, c.WAIT), (5, c.DONE)]
        self.assertEqual(c.phases(items), [1, 2, 3, 4, 5])
        for broken in (items[1:], items[:-1], items + [(6, c.DONE)]):
            with self.assertRaises(ValueError):
                c.phases(broken)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            c.index([dict(arm="A", source_id="k")] * 2, "A")

    def test_paired_not_difference_of_medians(self):
        def make(values):
            return {i: dict.fromkeys(("ttft_ms", "e2e_ms", "tpot_ms"), v)
                    for i, v in enumerate(values)}
        data = c.compare(make([10, 12, 14]), make([50, 10, 11]), range(3))
        self.assertEqual(data["e2e_ms"], dict(median_delta=2, lower=1, tied=0))


if __name__ == "__main__":
    unittest.main()
