"""Bound clock offsets through a short-lived internal TCP timestamp exchange."""

import argparse
import json
import socket
import time


def server(args):
    expected = args.challenge.encode("ascii")
    with socket.socket() as listener:
        listener.bind((args.address, 0))
        listener.listen(4)
        listener.settimeout(1)
        print(listener.getsockname()[1], flush=True)
        deadline = time.monotonic() + 180
        served = 0
        while time.monotonic() < deadline and served < args.samples:
            try:
                client, _ = listener.accept()
                with client:
                    client.settimeout(0.5)
                    message = client.makefile("rb").readline(128).rstrip(b"\n")
                    if message != expected:
                        continue
                    wall_ns = time.time_ns()
                    monotonic_ns = time.monotonic_ns()
                    client.sendall(f"{wall_ns} {monotonic_ns}\n".encode("ascii"))
                    served += 1
            except (TimeoutError, ConnectionError):
                continue
        if served != args.samples:
            raise SystemExit(f"Clock calibration only served {served} samples")


def sample(args):
    command = (args.challenge + "\n").encode("ascii")
    for index in range(args.samples):
        with socket.create_connection((args.address, args.port), timeout=2) as connection:
            begin_wall_ns = time.time_ns()
            begin_mono_ns = time.monotonic_ns()
            connection.sendall(command)
            remote_wall, remote_mono = map(int, connection.makefile("rb").readline(128).split())
            end_mono_ns = time.monotonic_ns()
            end_wall_ns = time.time_ns()
        print(json.dumps({
            "remote_host": args.address, "sample": index,
            "reference_begin_wall_ns": begin_wall_ns, "reference_end_wall_ns": end_wall_ns,
            "remote_wall_ns": remote_wall, "remote_monotonic_ns": remote_mono,
            "roundtrip_ns": end_mono_ns - begin_mono_ns,
            "offset_lower_ns": remote_wall - end_wall_ns, "offset_upper_ns": remote_wall - begin_wall_ns,
        }), flush=True)
        time.sleep(0.04)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("address")
    parser.add_argument("challenge")
    parser.add_argument("--port", type=int)
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    (sample if args.port else server)(args)


if __name__ == "__main__":
    main()
