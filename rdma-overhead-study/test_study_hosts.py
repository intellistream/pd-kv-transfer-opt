import json
from pathlib import Path
import tempfile
import unittest

from study_hosts import load_hosts


class StudyHostsTest(unittest.TestCase):
    def test_distinct_private_hosts_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hosts.json"
            hosts = {"prefill_host": "192.0.2.1", "decode_host": "192.0.2.2",
                     "prefill_hostname": "prefill", "decode_hostname": "decode"}
            path.write_text(json.dumps(hosts))
            self.assertEqual(load_hosts(path), hosts)
            hosts["decode_host"] = hosts["prefill_host"]
            path.write_text(json.dumps(hosts))
            with self.assertRaises(ValueError):
                load_hosts(path)


if __name__ == "__main__":
    unittest.main()
