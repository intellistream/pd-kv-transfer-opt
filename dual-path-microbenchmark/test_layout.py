import unittest

from layout import BLOCK_BYTES, GIB, MAX_BLOCKS, PAGE_BYTES, allocate_local, blocks, candidate_ratios, page_order, rdma_ranges


class LayoutTest(unittest.TestCase):
    def test_sizes_and_full_coverage(self):
        self.assertEqual([blocks(n) for n in (12, 24, 36)], [1024, 2048, 3072])
        self.assertEqual(sorted(page_order(1024)), list(range(1024)))
        for layout in ("contiguous", "kv-pages"):
            for size in (12, 24, 36):
                local = allocate_local(layout, size, .4)
                regions = rdma_ranges(layout, size, local, 0, 0)
                self.assertEqual(local + sum(length for _, _, length in regions), size * GIB)
                self.assertTrue(all(length > 0 for _, _, length in regions))

    def test_scattered_destinations_disjoint(self):
        count = blocks(12)
        local = allocate_local("kv-pages", 12, .5) // BLOCK_BYTES
        destinations = {dst for dst, _, _ in rdma_ranges("kv-pages", 12, local * BLOCK_BYTES, 0, 0)}
        self.assertEqual(len(destinations), 96 * (count - local))
        order = page_order(count)
        local_destinations = {(component * MAX_BLOCKS + page) * PAGE_BYTES
                              for component in range(96) for page in order[:local]}
        self.assertFalse(destinations & local_destinations)

    def test_ratio_offsets(self):
        self.assertEqual(candidate_ratios(100, 100), [.4, .5, .6])
        self.assertAlmostEqual(candidate_ratios(10, 90)[0], 0.0)


if __name__ == "__main__":
    unittest.main()
