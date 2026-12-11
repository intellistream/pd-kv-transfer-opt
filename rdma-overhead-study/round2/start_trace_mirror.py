"""Start a private, authenticated mirror server for one experiment node."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import ssl
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("private", type=Path)
args = parser.parse_args()
root = args.root.resolve(strict=True)
private = args.private.resolve()
if private.exists():
    raise FileExistsError(private)
os.umask(0o077)
private.mkdir(parents=True)
key, cert = private / "key.pem", private / "cert.pem"
subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-nodes",
                "-days", "2", "-subj", "/CN=experiment-trace-mirror", "-keyout", str(key),
                "-out", str(cert)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
secret = secrets.token_hex(32)
(private / "secret").write_text(secret)
descriptor = private / "server.json"
with (private / "server.log").open("xb") as log:
    process = subprocess.Popen([sys.executable, str(Path(__file__).with_name("trace_mirror.py")),
                                "serve", str(root), "--cert", str(cert), "--key", str(key),
                                "--secret-file", str(private / "secret"), "--descriptor", str(descriptor)],
                               stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
(private / "server.pid").write_text(str(process.pid) + "\n")
deadline = time.monotonic() + 15
while time.monotonic() < deadline:
    if descriptor.exists():
        result = json.loads(descriptor.read_text())
        result.update(secret=secret, certificate_sha256=hashlib.sha256(
            ssl.PEM_cert_to_DER_cert(cert.read_text())).hexdigest())
        print(json.dumps(result), flush=True)
        raise SystemExit(0)
    if process.poll() is not None:
        raise RuntimeError((private / "server.log").read_text(errors="replace"))
    time.sleep(.1)
raise TimeoutError("mirror server did not become ready")
