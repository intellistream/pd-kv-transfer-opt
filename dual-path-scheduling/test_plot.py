import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PlotTest(unittest.TestCase):
    def test_writes_figures_for_valid_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "analysis"
            data.mkdir()
            latency = {"p50": 5}
            transfer = {"bytes": 1024, "effective_gbps": {"p50": 2}}
            result = {arm: {"throughput_tokens_s": 10, "ttft_ms": latency, "tpot_ms": latency,
                            "e2e_ms": latency, "H2D": transfer, "RDMA": transfer, "D2H": transfer}
                      for arm in "ABC"}
            (data / "summary.json").write_text(json.dumps(result))
            subprocess.run([sys.executable, str(Path(__file__).with_name("plot.py")), str(root)],
                           check=True, capture_output=True)
            self.assertEqual(len(list((root / "figures").glob("*.png"))), 5)


if __name__ == "__main__":
    unittest.main()
