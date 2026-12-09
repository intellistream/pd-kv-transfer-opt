"""Read and set the RDMA port shaper on the local 910B host."""

import re
import subprocess
import time


PORTS = range(8)
LIMITS = re.compile(r"bw_limit\[(\d+) Mbps\],\s*bw_max\[(\d+) Mbps\],\s*bw_cur\[(\d+) Mbps\]")
COUNTERS = ("mac_tx_total_oct_num", "mac_rx_total_oct_num", "mac_rx_pfc_pkt_num",
            "mac_tx_pfc_pkt_num", "roce_tx_cnp_pkt_num", "roce_new_pkt_rty_num")


def validate_port_rates(rates, *, ports=PORTS):
    rates = tuple(rates)
    if len(rates) != len(ports) or any(type(rate) is not int or not 10000 <= rate <= 200000 for rate in rates):
        raise ValueError(f"Specify {len(ports)} integer port rates in the range 10000–200000 Mbps.")
    return rates


class Shaper:
    def __init__(self, path, sudo=False, *, ports=PORTS):
        self.command = (["sudo", "-n"] if sudo else []) + [str(path)]
        self.ports = tuple(ports)
        if (not self.ports or len(set(self.ports)) != len(self.ports)
                or any(type(port) is not int or port not in PORTS for port in self.ports)):
            raise ValueError("Select distinct physical ports from 0–7.")

    def call(self, port, *flags):
        answer = subprocess.run([*self.command, "-i", str(port), *flags], text=True, capture_output=True, timeout=8)
        if answer.returncode:
            raise RuntimeError(f"Port {port} {flags} returned {answer.returncode}: {answer.stderr.strip()}")
        return answer.stdout.strip()

    def read(self):
        values = {}
        for port in self.ports:
            raw = self.call(port, "-shaping", "-g")
            match = LIMITS.fullmatch(raw)
            if not match:
                raise ValueError(f"Unrecognized shaping reply on port {port}: {raw}")
            values[port] = dict(zip(("configured_Mbps", "maximum_Mbps", "current_Mbps"), map(int, match.groups())))
        return values

    def set(self, port, mbps):
        if not 10000 <= mbps <= 200000:
            raise ValueError(f"Invalid port cap: {mbps}")
        self.call(port, "-shaping", "-s", "bw_limit", str(mbps))

    def apply(self, gbps):
        per_port, remainder = divmod(gbps * 1000, len(self.ports))
        if remainder:
            raise ValueError("Aggregate cap must divide equally across the selected ports.")
        return self.apply_ports([per_port] * len(self.ports))

    def apply_ports(self, rates):
        requested = dict(zip(self.ports, validate_port_rates(rates, ports=self.ports), strict=True))
        for port, rate in requested.items():
            self.set(port, rate)
        actual = self.read()
        if any(actual[port]["configured_Mbps"] != rate or actual[port]["current_Mbps"] != rate
               for port, rate in requested.items()):
            raise RuntimeError(f"Shaper readback differs from requested port caps: {actual}")
        return actual

    def restore(self, before):
        errors = {}
        for port, value in before.items():
            for _ in range(3):
                try:
                    self.set(port, value["configured_Mbps"])
                    errors.pop(port, None)
                    break
                except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                    errors[port] = str(exc)
                    time.sleep(.5)
        after = self.read()
        return {"requested": before, "verified": after, "errors": errors, "restored": before == after}

    def sample(self):
        records = []
        for port in self.ports:
            start = time.monotonic_ns()
            text = self.call(port, "-stat", "-g")
            end = time.monotonic_ns()
            counters = {k: int(v) for k, v in re.findall(r"^\s*([a-z][a-z0-9_]*):\s*(\d+)\s*$", text, re.M) if k in COUNTERS}
            if "mac_tx_total_oct_num" not in counters:
                raise RuntimeError(f"Missing TX counter on port {port}")
            records.append({"port": port, "monotonic_ns": (start + end) // 2, "counters": counters})
        return {"unix_ns": time.time_ns(), "ports": records}


class WorkspaceShaper(Shaper):
    """Use the workspace's administrator-provided host shaping proxy."""

    def __init__(self, *, ports):
        super().__init__("/usr/local/bin/hccn_tool", ports=ports)
        self.attempted = set()
        self.operations = []

    def call(self, port, *flags):
        if flags != ("-shaping", "-g"):
            return super().call(port, *flags)
        answer = subprocess.run(["/usr/local/bin/npc-hccn-shaper", "get", "-i", str(port)],
                                check=True, text=True, capture_output=True, timeout=20)
        return answer.stdout.strip()

    def set(self, port, mbps):
        validate_port_rates([mbps], ports=[port])
        self.attempted.add(port)
        self.record_change(port, "set", [*self.command, "-i", str(port),
                                        "-shaping", "-s", "bw_limit", str(mbps)])

    def record_change(self, port, operation, argv):
        answer = subprocess.run(argv, text=True, capture_output=True, timeout=25)
        self.operations.append({"port": port, "operation": operation, "returncode": answer.returncode,
                                "stdout": answer.stdout.strip(), "stderr": answer.stderr.strip()})
        # Some driver versions return 12 even though the rate has changed.
        if answer.returncode not in (0, 12):
            raise RuntimeError(f"Port {port} {operation} returned {answer.returncode}: {answer.stderr.strip()}")

    def restore(self, before):
        errors = {}
        for port in sorted(self.attempted):
            try:
                self.record_change(port, "restore", ["/usr/local/bin/npc-hccn-shaper", "restore", "-i", str(port)])
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                errors[port] = str(exc)
        after = self.read()
        return {"requested": before, "verified": after, "errors": errors, "restored": before == after,
                "operations": self.operations}
