import hashlib
import json
from pathlib import Path
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import unittest


@unittest.skipUnless(shutil.which("openssl"), "openssl is needed for the TLS mirror test")
class MirrorTest(unittest.TestCase):
    def test_append_resume_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            trace = source / "D0/trace"
            trace.mkdir(parents=True)
            file = trace / "events-1.jsonl"
            file.write_bytes(b"first\n")
            key, cert = root / "key.pem", root / "cert.pem"
            subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-nodes",
                            "-days", "1", "-subj", "/CN=mirror-test", "-keyout", str(key), "-out", str(cert)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            secret, descriptor = root / "secret", root / "server.json"
            secret.write_text("0123456789abcdef" * 4)
            script = str(Path(__file__).with_name("trace_mirror.py"))
            server = subprocess.Popen([sys.executable, script, "serve", str(source), "--listen", "127.0.0.1",
                                       "--cert", str(cert), "--key", str(key), "--secret-file", str(secret),
                                       "--descriptor", str(descriptor)], stdout=subprocess.DEVNULL)
            client = None
            try:
                for _ in range(100):
                    if descriptor.exists():
                        break
                    time.sleep(.05)
                config = json.loads(descriptor.read_text())
                config["secret"] = secret.read_text()
                config["certificate_sha256"] = hashlib.sha256(
                    ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest()
                descriptor.write_text(json.dumps(config))
                destination, stop, status = root / "destination", root / "stop", root / "status.json"
                client = subprocess.Popen([sys.executable, script, "pull", "--host", "127.0.0.1",
                                           "--descriptor", str(descriptor), "--destination", str(destination),
                                           "--status", str(status), "--stop-file", str(stop), "--interval", ".1"])
                target = destination / "D0/trace/events-1.jsonl"
                for expected in (b"first\n", b"first\nsecond\n"):
                    if expected.endswith(b"second\n"):
                        with file.open("ab") as stream:
                            stream.write(b"second\n")
                    for _ in range(200):
                        if target.exists() and target.read_bytes() == expected:
                            break
                        time.sleep(.05)
                    self.assertEqual(target.read_bytes(), expected)
                stop.touch()
                self.assertEqual(client.wait(timeout=10), 0)
            finally:
                if client is not None and client.poll() is None:
                    client.terminate()
                    client.wait(timeout=10)
                server.terminate()
                server.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
