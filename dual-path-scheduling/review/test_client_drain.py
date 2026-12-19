"""Synthetic fixtures for the client clock reader. No private input is required."""
import hashlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import client_drain as cd

S = 10**9


def fixture():
    return [
        dict(event="planned", formal_start_monotonic_ns=S, formal_end_monotonic_ns=5*S,
             drain_seconds=3),
        dict(event="formal_started", monotonic_ns=S),
        dict(event="sent", phase="warmup", request_id="w", monotonic_ns=0),
        dict(event="sent", phase="measured", request_id="a", monotonic_ns=2*S),
        dict(event="tokens", request_id="a", received_ns=4*S, ids=[0, 1]),
        dict(event="tokens", request_id="a", received_ns=5*S, ids=[2]),
        dict(event="submission_stopped", monotonic_ns=5*S+1),
        dict(event="tokens", request_id="a", received_ns=6*S, ids=[3]),
        dict(event="finished", request_id="a", monotonic_ns=7*S, output_count=4,
             status="complete"),
        dict(event="drain_finished", monotonic_ns=8*S)]


class ClientTest(unittest.TestCase):
    def test_boundaries(self):
        t = cd.summarize(fixture())["timing"]
        self.assertEqual(t["elapsed_s"], 6)
        self.assertEqual(t["planned_stop"]["received_tokens"], 2)
        self.assertEqual(t["observed_stop"]["received_tokens"], 1)
        self.assertEqual(t["observed_stop"]["whole_request_tokens"], 4)

    def test_no_rate_on_incomplete(self):
        self.assertIsNone(cd.summarize(fixture()[:6])["timing"])
        events = fixture()
        events[-2]["status"] = "failed"
        self.assertIsNone(cd.summarize(events)["timing"])

    def test_bad_log(self):
        for i, change in [(3, dict(monotonic_ns=6*S)), (8, dict(output_count=3)),
                          (7, dict(received_ns=8*S)), (8, dict(monotonic_ns=9*S))]:
            events = fixture()
            events[i].update(change)
            with self.assertRaises(ValueError):
                cd.summarize(events)

    def test_digest_and_public_totals(self):
        blob = b"".join(json.dumps(e).encode()+b"\n" for e in fixture())
        summary = dict(A=dict(submitted=1, complete=1, failed=0, unfinished=0,
                              output_tokens=4, elapsed_s=6))
        for digest in (hashlib.sha256(blob).hexdigest(), "wrong"):
            manifest = dict(client_trace_sha256=dict(A=digest))
            with patch.object(Path, "read_text", side_effect=[json.dumps(manifest), json.dumps(summary)]), \
                    patch.object(Path, "open", return_value=io.BytesIO(blob)):
                if digest == "wrong":
                    with self.assertRaisesRegex(ValueError, "digest"):
                        cd.inspect(Path("log"), Path("archive"), "A")
                else:
                    self.assertEqual(cd.inspect(Path("log"), Path("archive"), "A")["submitted"], 1)


if __name__ == "__main__":
    unittest.main()
