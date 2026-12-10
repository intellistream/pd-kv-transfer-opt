"""Archive an experiment file over the private network with TLS pinning."""

import argparse
import hashlib
import hmac
import json
from pathlib import Path
import socket
import ssl
import time


CHUNK_SIZE = 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def serve(args):
    size = args.path.stat().st_size
    digest = sha256(args.path)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(args.certificate, args.key)
    with socket.socket() as listener:
        listener.bind((args.bind, 0))
        listener.listen(4)
        listener.settimeout(1)
        descriptor = {"port": listener.getsockname()[1], "size": size, "sha256": digest}
        print(json.dumps(descriptor), flush=True)
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            try:
                client, _ = listener.accept()
                with client:
                    client.settimeout(15)
                    with tls.wrap_socket(client, server_side=True) as channel, channel.makefile("rb") as wire:
                        line = wire.readline(128).rstrip(b"\n")
                        if not hmac.compare_digest(line, args.challenge.encode("ascii")):
                            continue
                        channel.settimeout(180)
                        with args.path.open("rb") as file:
                            while chunk := file.read(CHUNK_SIZE):
                                channel.sendall(chunk)
                        if wire.readline(128) != b"ok\n":
                            continue
                        print("verified receipt", flush=True)
                        return
            except (TimeoutError, ssl.SSLError, ConnectionError):
                continue
        raise TimeoutError("No valid evidence download completed")


def fetch(args):
    if args.path.exists():
        raise FileExistsError(args.path)
    partial = args.path.with_name(args.path.name + ".partial")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.check_hostname = False
    tls.verify_mode = ssl.CERT_NONE
    with socket.create_connection((args.host, args.port), timeout=30) as client:
        with tls.wrap_socket(client) as channel, channel.makefile("rb") as wire:
            certificate = hashlib.sha256(channel.getpeercert(binary_form=True)).hexdigest()
            if not hmac.compare_digest(certificate, args.pin):
                raise ValueError("TLS certificate differs from trusted receiver fingerprint")
            channel.sendall(args.challenge.encode("ascii") + b"\n")
            channel.settimeout(240)
            with partial.open("xb") as file:
                digest = hashlib.sha256()
                remaining = args.size
                while remaining:
                    block = wire.read(min(remaining, CHUNK_SIZE))
                    if not block:
                        raise EOFError(f"{remaining} evidence bytes missing")
                    remaining -= len(block)
                    digest.update(block)
                    file.write(block)
                if not hmac.compare_digest(digest.hexdigest(), args.sha256):
                    raise ValueError("Evidence SHA-256 mismatch")
            partial.replace(args.path)
            channel.sendall(b"ok\n")
    print(json.dumps({"size": args.size, "sha256": args.sha256, "archive": str(args.path)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    server = action.add_parser("serve")
    server.add_argument("bind")
    server.add_argument("certificate", type=Path)
    server.add_argument("key", type=Path)
    client = action.add_parser("fetch")
    client.add_argument("host")
    client.add_argument("port", type=int)
    client.add_argument("pin")
    client.add_argument("size", type=int)
    client.add_argument("sha256")
    for mode in (server, client):
        mode.add_argument("challenge")
        mode.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "fetch" and args.size <= 0:
        parser.error("Evidence size must be positive")
    (serve if args.action == "serve" else fetch)(args)


if __name__ == "__main__":
    main()
