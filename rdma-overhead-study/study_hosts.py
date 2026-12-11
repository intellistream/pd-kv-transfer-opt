"""Read the experiment deployment addresses from a private JSON file."""

import ipaddress
import json
from pathlib import Path


def load_hosts(path):
    hosts = json.loads(Path(path).read_text())
    required = {"prefill_host", "decode_host", "prefill_hostname", "decode_hostname"}
    if set(hosts) != required or any(not isinstance(v, str) or not v for v in hosts.values()):
        raise ValueError("host file must contain four nonempty host and hostname fields")
    for key in ("prefill_host", "decode_host"):
        ipaddress.ip_address(hosts[key])
    if hosts["prefill_host"] == hosts["decode_host"]:
        raise ValueError("prefill and decode hosts must be different")
    return hosts
