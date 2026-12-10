import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MirrorVerificationTest(unittest.TestCase):
    def test_matching_mirror_and_corrupted_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source, mirror = base / "source", base / "mirror"
            for root in (source, mirror):
                (root / "D0/trace").mkdir(parents=True)
                (root / "D0/trace/events-1.jsonl").write_text('{"event_type":"test"}\n')
                (root / "D0/serve.log").write_text("output\n")
            script = Path(__file__).with_name("verify_mirrored_evidence.py")
            receipt = base / "source-hashes.json"
            subprocess.run([sys.executable, str(script), str(source), str(receipt)],
                           check=True, capture_output=True)
            self.assertEqual(len(json.loads(receipt.read_text())), 2)
            cmd = [sys.executable, str(script), str(mirror), str(receipt), "--verify"]
            subprocess.run(cmd, check=True, capture_output=True)
            (mirror / "D0/trace/events-1.jsonl").write_text("corrupted\n")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
