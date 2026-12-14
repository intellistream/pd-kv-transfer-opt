"""Mirror append-only experiment evidence to the CPU workspace over pinned TLS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import ssl
import time

CHUNK = 1024 * 1024
ENGINES = tuple(f"{prefix}{rank}" for prefix in ("P", "D", "pair") for rank in range(4))


def files(root):
    paths = []
    for name in ENGINES:
        directory = root / name
        if not directory.is_dir():
            continue
        paths.extend(p for p in (directory / "trace").glob("*.jsonl") if p.is_file())
        paths.extend(p for p in (directory / "serve.log", directory / "launch.json", directory / "service.pid") if p.is_file())
    paths.extend(p for p in root.glob("ports*.jsonl") if p.is_file())
    for name in ("npu-before.txt", "npu-mapping.txt", "shaper-before.json", "shutdown.json", "store.json", "store-metrics.jsonl", "master.log"):
        if (root / name).is_file():
            paths.append(root / name)
    return sorted(paths)


def line(wire, maximum=1024 * 1024):
    raw = wire.readline(maximum + 1)
    if not raw or len(raw) > maximum or not raw.endswith(b"\n"):
        raise EOFError("incomplete or oversized mirror message")
    return json.loads(raw)


def serve(args):
    root = args.root.resolve(strict=True)
    secret = args.secret_file.read_text().strip()
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(args.cert, args.key)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.listen, 0))
        listener.listen(4)
        descriptor = {"port": listener.getsockname()[1]}
        args.descriptor.write_text(json.dumps(descriptor) + "\n")
        os.chmod(args.descriptor, 0o600)
        print("mirror server ready", flush=True)
        while True:
            client, _ = listener.accept()
            try:
                with client, tls.wrap_socket(client, server_side=True) as channel:
                    channel.settimeout(30)
                    with channel.makefile("rb") as wire:
                        request = line(wire)
                        if not __import__("hmac").compare_digest(request.get("secret", ""), secret):
                            continue
                        offsets = request.get("offsets", {})
                        backlog = 0
                        for path in files(root):
                            name = path.relative_to(root).as_posix()
                            offset = offsets.get(name, 0)
                            if not isinstance(offset, int) or offset < 0:
                                raise ValueError("invalid mirror offset")
                            size = path.stat().st_size
                            if offset > size:
                                raise ValueError(f"source evidence was truncated: {name}")
                            backlog += size - offset
                            if size == offset:
                                continue
                            with path.open("rb") as stream:
                                stream.seek(offset)
                                chunk = stream.read(min(CHUNK, size - offset))
                            if not chunk:
                                continue
                            header = {"path": name, "offset": offset, "length": len(chunk),
                                      "sha256": hashlib.sha256(chunk).hexdigest()}
                            channel.sendall((json.dumps(header, separators=(",", ":")) + "\n").encode())
                            channel.sendall(chunk)
                        channel.sendall((json.dumps({"done": True, "backlog_bytes": backlog}) + "\n").encode())
            except (ConnectionError, TimeoutError, ssl.SSLError, OSError, ValueError, EOFError) as error:
                print(f"mirror request: {type(error).__name__}: {error}", flush=True)


def safe_path(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("invalid evidence path")
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError("evidence path escapes destination")
    return path


def pull(args):
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.descriptor.read_text())
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    tls.check_hostname = False
    tls.verify_mode = ssl.CERT_NONE
    status_path = args.status
    while not args.stop_file.exists():
        offsets = {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()}
        try:
            with socket.create_connection((args.host, config["port"]), timeout=10) as client:
                with tls.wrap_socket(client) as channel, channel.makefile("rb") as wire:
                    peer = hashlib.sha256(channel.getpeercert(binary_form=True)).hexdigest()
                    if not __import__("hmac").compare_digest(peer, config["certificate_sha256"]):
                        raise ValueError("mirror certificate fingerprint changed")
                    channel.settimeout(60)
                    channel.sendall((json.dumps({"secret": config["secret"], "offsets": offsets}) + "\n").encode())
                    copied = 0
                    while True:
                        item = line(wire)
                        if item.get("done"):
                            break
                        count = item["length"]
                        if not 0 < count <= CHUNK:
                            raise ValueError("invalid chunk length")
                        data = wire.read(count)
                        if len(data) != count or hashlib.sha256(data).hexdigest() != item["sha256"]:
                            raise ValueError("mirror chunk checksum mismatch")
                        target = safe_path(root, item["path"])
                        target.parent.mkdir(parents=True, exist_ok=True)
                        actual = target.stat().st_size if target.exists() else 0
                        if actual != item["offset"]:
                            raise ValueError("destination offset changed during transfer")
                        with target.open("ab") as stream:
                            stream.write(data)
                            stream.flush()
                        copied += count
            status = {"last_success_wall_ns": time.time_ns(), "backlog_bytes": item["backlog_bytes"],
                      "copied_bytes": copied}
        except (OSError, ValueError, KeyError, EOFError, ssl.SSLError) as error:
            status = {"error": f"{type(error).__name__}: {error}", "wall_ns": time.time_ns()}
        temporary = status_path.with_suffix(status_path.suffix + ".new")
        temporary.write_text(json.dumps(status) + "\n")
        temporary.replace(status_path)
        time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    server = sub.add_parser("serve")
    server.add_argument("root", type=Path)
    server.add_argument("--listen", default="0.0.0.0")
    server.add_argument("--cert", type=Path, required=True)
    server.add_argument("--key", type=Path, required=True)
    server.add_argument("--secret-file", type=Path, required=True)
    server.add_argument("--descriptor", type=Path, required=True)
    client = sub.add_parser("pull")
    client.add_argument("--host", required=True)
    client.add_argument("--descriptor", type=Path, required=True)
    client.add_argument("--destination", type=Path, required=True)
    client.add_argument("--status", type=Path, required=True)
    client.add_argument("--stop-file", type=Path, required=True)
    client.add_argument("--interval", type=float, default=2.0)
    args = parser.parse_args()
    (serve if args.mode == "serve" else pull)(args)


if __name__ == "__main__":
    main()
