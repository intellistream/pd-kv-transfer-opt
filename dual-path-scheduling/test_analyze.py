import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class AnalysisTest(unittest.TestCase):
    def test_formal_tokens_ready_and_paired_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "nodes/180/D0/trace"
            trace.mkdir(parents=True)
            (root / "nodes/180/D1/trace").mkdir(parents=True)
            events = []
            for arm in "ABC":
                request = f"dualpath-{arm}-B3-pair0-128-42-measured-1"
                directory = root / arm / "B3"
                directory.mkdir(parents=True)
                client = [
                    {"event": "planned", "formal_start_monotonic_ns": 100},
                    {"event": "formal_started", "wall_ns": 1000},
                    {"event": "submission_stopped", "wall_ns": 2000},
                    {"event": "sent", "phase": "measured", "request_id": request,
                     "source_id": "shared", "session_id": "s", "pair": "pair0", "input_tokens": 128},
                    {"event": "tokens", "request_id": request, "received_ns": 150, "ids": [1]},
                    {"event": "tokens", "request_id": request, "received_ns": 200, "ids": [2]},
                    {"event": "finished", "request_id": request, "status": "complete", "output_count": 2,
                     "request_start_ns": 110, "first_token_ns": 150, "last_token_ns": 200, "monotonic_ns": 210},
                ]
                (directory / "client.jsonl").write_text("".join(json.dumps(e) + "\n" for e in client))
                events.extend([
                    {"event_type": "decode_wait_remote_kv_start", "request_id": request, "timestamp_monotonic_ns": 120},
                    {"event_type": "decode_kv_ready", "request_id": request, "timestamp_monotonic_ns": 160},
                ])
            (trace / "events-1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            subprocess.run([sys.executable, str(Path(__file__).with_name("analyze.py")), str(root)],
                           check=True, capture_output=True)
            results = json.loads((root / "analysis/summary.json").read_text())
            self.assertEqual(results["A"]["output_tokens"], 2)
            self.assertEqual(results["A"]["completed_request_output_tokens"], 2)
            self.assertEqual(results["A"]["complete"], 1)
            self.assertEqual(results["B"]["d_kv_ready_ms"]["n"], 1)
            self.assertEqual(len((root / "analysis/paired.csv").read_text().splitlines()), 3)
            subprocess.run([sys.executable, str(Path(__file__).with_name("analyze.py")),
                            str(root), "--available-d-arms", "C"],
                           check=True, capture_output=True)
            results = json.loads((root / "analysis/summary.json").read_text())
            self.assertFalse(results["A"]["d_raw_trace_available"])
            self.assertFalse(results["B"]["d_raw_trace_available"])
            self.assertTrue(results["C"]["d_raw_trace_available"])
            self.assertIsNone(results["A"]["H2D"]["bytes"])
            self.assertIsNone(results["B"]["RDMA"]["tasks"])
            self.assertIsNone(results["A"]["preemption_local_restore"])
            self.assertIsNone(results["B"]["path_pairs"]["rank_pairs"])
            self.assertIsNone(results["B"]["h2d_with_other_request_rdma"]["tasks"])
            paired = json.loads((root / "analysis/paired_summary.json").read_text())
            self.assertIsNone(paired["C_minus_B"]["excluding_a_preemption_h2d"])


if __name__ == "__main__":
    unittest.main()
