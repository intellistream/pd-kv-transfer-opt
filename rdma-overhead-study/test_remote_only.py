import types
import unittest

from remote_only import instrument_lookup


class RemoteOnlyTest(unittest.TestCase):
    def test_hits_are_observed_without_loads(self):
        events = []
        request = types.SimpleNamespace(request_id="r1")
        wrapped = instrument_lookup(lambda *args: (256, True),
                                    lambda *args, **kwargs: events.append((args, kwargs)))
        self.assertEqual(wrapped(object(), request, 128), (0, False))
        self.assertEqual(events[0][1]["dram_prefix_match_tokens"], 256)
        self.assertEqual(events[0][1]["hbm_computed_tokens"], 128)

    def test_unresolved_lookup_keeps_retry_semantics(self):
        wrapped = instrument_lookup(lambda *args: (None, False), lambda *args, **kwargs: None)
        self.assertEqual(wrapped(object(), types.SimpleNamespace(request_id="r2"), 0),
                         (None, False))


if __name__ == "__main__":
    unittest.main()
