import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class HistoricalPortsTest(unittest.TestCase):
    def test_original_clock_and_formal_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "new"
            old = Path(tmp) / "old"
            root.mkdir()
            old.mkdir()
            (old / "clock-112-before.jsonl").write_text(json.dumps(
                {"roundtrip_ns": 4, "offset_lower_ns": 8, "offset_upper_ns": 12}) + "\n")
            for arm, begin in (("A", 100), ("B", 300)):
                directory = root / arm / "B3"
                directory.mkdir(parents=True)
                events = [{"event": "formal_started", "wall_ns": begin},
                          {"event": "submission_stopped", "wall_ns": begin + 100}]
                (directory / "client.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
            port_dir = root / "historical-p-ports"
            port_dir.mkdir()
            def sample(wall, mono, value):
                return {"wall_ns": wall, "ports": [
                    {"port": i, "monotonic_ns": mono,
                     "counters": {"mac_tx_total_oct_num": value, "mac_rx_total_oct_num": value}}
                    for i in range(4)]}
            samples = [sample(100, 0, 0), sample(130, 1000000000, 100),
                       sample(330, 2000000000, 200)]
            (port_dir / "ports.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
            subprocess.run([sys.executable, str(Path(__file__).with_name("historical_p_ports.py")),
                            str(root), str(old)], check=True, capture_output=True)
            result = json.loads((root / "analysis/historical_p_ports_summary.json").read_text())
            self.assertEqual(result["A"]["tx_gbps"]["n"], 1)
            self.assertEqual(result["B"]["tx_gbps"]["n"], 1)
            self.assertAlmostEqual(result["A"]["tx_gbps"]["mean"], 0.0000032)


if __name__ == "__main__":
    unittest.main()
