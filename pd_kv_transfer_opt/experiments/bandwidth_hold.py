"""Hold a verified per-host RDMA cap while a controller keeps stdin open."""

import argparse
import json
from pathlib import Path
import signal
import sys
import time

from pd_kv_transfer_opt.experiments.hardware import PORTS, Shaper, WorkspaceShaper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-gbps", type=int, required=True, help="Total egress cap across the selected ports.")
    parser.add_argument("--port", type=int, action="append", choices=PORTS,
                        help="Physical port to shape. Repeat to select a subset. Defaults to all eight.")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--hold-seconds", type=int, default=900)
    parser.add_argument("--hccn-tool", default="/usr/local/Ascend/driver/tools/hccn_tool")
    parser.add_argument("--sudo", action="store_true")
    parser.add_argument("--workspace-shaper", action="store_true",
                        help="Use the scoped host proxy for writes, readback and restoration.")
    parser.add_argument("--until-file", type=Path, help="Restore after this stop file appears.")
    parser.add_argument("--lease-seconds", type=int,
                        help="Restore if the stop file's .lease companion stops being refreshed.")
    args = parser.parse_args()
    ports = args.port if args.port is not None else PORTS
    if (len(set(ports)) != len(ports)
            or not 10 * len(ports) <= args.aggregate_gbps <= 200 * len(ports) or args.hold_seconds < 1):
        parser.error("Use distinct ports, a 10–200 Gbps cap per port, and a positive hold time.")

    if args.workspace_shaper and (args.sudo or args.port is None):
        parser.error("The workspace shaper requires explicitly allocated ports and uses its own authorization.")
    if args.lease_seconds is not None and (args.until_file is None or args.lease_seconds < 1):
        parser.error("A positive lease duration requires --until-file.")
    lease = (args.until_file.with_name(args.until_file.name + ".lease")
             if args.lease_seconds is not None else None)

    def interrupt(signum, _frame):
        raise InterruptedError(signal.Signals(signum).name)

    with args.receipt.open("x", encoding="utf-8", buffering=1) as receipts:
        def record(event, **fields):
            line = json.dumps({"event": event, "unix_ns": time.time_ns(),
                               "monotonic_ns": time.monotonic_ns(), **fields})
            receipts.write(line + "\n")
            print(line, flush=True)

        signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM)
        for signum in signals:
            signal.signal(signum, interrupt)
        shaper = WorkspaceShaper(ports=ports) if args.workspace_shaper else Shaper(args.hccn_tool, args.sudo, ports=ports)
        original = shaper.read()
        record("initial", ports=original)
        try:
            refresh = lease.stat().st_mtime_ns if lease is not None else None
            last_refresh = time.monotonic()
            readback = shaper.apply(args.aggregate_gbps)
            record("applied", aggregate_Gbps=args.aggregate_gbps, ports=readback)
            signal.alarm(args.hold_seconds)
            if args.until_file is None:
                sys.stdin.buffer.read(1)
            else:
                while not args.until_file.exists():
                    if lease is not None:
                        latest = lease.stat().st_mtime_ns
                        if latest != refresh:
                            refresh = latest
                            last_refresh = time.monotonic()
                        if time.monotonic() - last_refresh >= args.lease_seconds:
                            record("lease_expired")
                            break
                    time.sleep(1)
        finally:
            for signum in signals:
                signal.signal(signum, signal.SIG_IGN)
            signal.alarm(0)
            receipt = shaper.restore(original)
            record("restored", **receipt)
            if not receipt["restored"]:
                raise RuntimeError("Port restoration did not match the initial configuration.")


if __name__ == "__main__":
    main()
