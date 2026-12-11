import hashlib
from pathlib import Path
import tempfile
import unittest

from download_model import file_digest


class ModelIntegrityTest(unittest.TestCase):
    def test_lfs_and_git_blob_digests(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model-config"
            payload = b"model metadata\n"
            path.write_bytes(payload)
            self.assertEqual(file_digest(path, "sha256", len(payload)), hashlib.sha256(payload).hexdigest())
            expected = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
            self.assertEqual(file_digest(path, "git-sha1", len(payload)), expected)


if __name__ == "__main__":
    unittest.main()
