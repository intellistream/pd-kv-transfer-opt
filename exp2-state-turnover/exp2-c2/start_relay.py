"""Launch a detached TLS evidence server and persist its fetch descriptor."""

import argparse
import hashlib
import json
from pathlib import Path
import secrets
import ssl
import subprocess
import sys
import time


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
args = parser.parse_args()
root = args.root.resolve(strict=True)
relay = root / "relay"
relay.mkdir(exist_ok=True)
cert, key = relay / "cert.pem", relay / "key.pem"
if not cert.exists() or not key.exists():
    subprocess.run([
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256", "-nodes",
        "-days", "1", "-subj", "/CN=exp2-c2-evidence", "-keyout", str(key), "-out", str(cert),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
archive = next(root.glob("node-112.tar.gz"), None) or next(root.glob("node-180.tar.gz"), None)
if archive is None:
    raise RuntimeError("node archive missing")
challenge = secrets.token_hex(32)
descriptor_file = relay / "descriptor.pending"
log = (relay / "server.log").open("wb")
process = subprocess.Popen([
    sys.executable, str(Path(__file__).resolve().parent / "relay_evidence.py"), "serve",
    "0.0.0.0", str(cert), str(key), challenge, str(archive),
], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(relay / "server.pid").write_text(str(process.pid) + "\n")
deadline = time.monotonic() + 15
while time.monotonic() < deadline:
    text = (relay / "server.log").read_text(errors="replace").strip().splitlines()
    if text and text[0].startswith("{"):
        descriptor = json.loads(text[0])
        descriptor.update({
            "challenge": challenge,
            "archive": archive.name,
            "certificate_sha256": hashlib.sha256(
                ssl.PEM_cert_to_DER_cert(cert.read_text())
            ).hexdigest(),
            "server_pid": process.pid,
        })
        (relay / "descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n")
        print(json.dumps(descriptor))
        raise SystemExit(0)
    if process.poll() is not None:
        raise RuntimeError((relay / "server.log").read_text(errors="replace"))
    time.sleep(.25)
raise TimeoutError("TLS relay did not publish a descriptor")
