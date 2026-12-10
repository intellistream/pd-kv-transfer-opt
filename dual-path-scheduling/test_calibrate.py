import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class CalibrationTest(unittest.TestCase):
    def test_uses_formal_a_and_b_payload_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trace = root / "D0/trace"
            trace.mkdir(parents=True)
            (root / "D1/trace").mkdir(parents=True)
            events = [
                dict(event_type="dram_job_planned", job_id=1, request_id="dualpath-B-B3-measured-1"),
                dict(event_type="dram_dma_submitted", direction="H2D", job_id=1, rank_id=0, h2d_begin_ns=10),
                dict(event_type="dram_dma_complete", direction="H2D", job_id=1, rank_id=0,
                     timestamp_monotonic_ns=1000000010, transfer_bytes=200),
                dict(event_type="transfer_api_enter", transfer_id="r", timestamp_monotonic_ns=10),
                dict(event_type="transfer_api_return", transfer_id="r", request_id="dualpath-A-B3-measured-1",
                     status=0, timestamp_monotonic_ns=1000000010, transfer_bytes=300),
            ]
            (trace / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            output = root / "policy.json"
            subprocess.run([sys.executable, str(Path(__file__).with_name("calibrate.py")),
                            str(root), str(output)], check=True, capture_output=True)
            result = json.loads(output.read_text())["bandwidth"]
            self.assertEqual(result["h2d_bytes_per_s"], 200)
            self.assertEqual(result["rdma_bytes_per_s"], 300)
            self.assertEqual(result["sources"], ["remote-only", "local-first"])


if __name__ == "__main__":
    unittest.main()
