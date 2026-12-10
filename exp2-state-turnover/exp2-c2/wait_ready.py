"""Wait for the four EXP2-C.2 engines and both P-side proxies."""

import json
import socket
import time
from urllib.request import ProxyHandler, build_opener


OPENER = build_opener(ProxyHandler({}))
ENGINES = ("192.168.0.84:8100", "192.168.0.84:8101",
           "192.168.0.6:8200", "192.168.0.6:8201")
PROXIES = ("192.168.0.84:8000", "192.168.0.84:8001")
deadline = time.monotonic() + 720
last = {}
while True:
    states = {}
    for address in ENGINES:
        try:
            with OPENER.open(f"http://{address}/health", timeout=3) as response:
                states[address] = response.status
        except Exception as error:
            states[address] = type(error).__name__
    for address in PROXIES:
        host, port = address.rsplit(":", 1)
        try:
            with socket.create_connection((host, int(port)), timeout=3):
                states[address] = "OPEN"
        except Exception as error:
            states[address] = type(error).__name__
    if all(value == "OPEN" for address, value in states.items() if address in PROXIES):
        engine_ready = True
        for address in ENGINES:
            try:
                with OPENER.open(f"http://{address}/metrics", timeout=3) as response:
                    text = response.read().decode()
                if not any("Offloading" in line or "offload" in line for line in text.splitlines()):
                    engine_ready = False
            except Exception:
                engine_ready = False
        if engine_ready:
            print(json.dumps({"ready": states}, sort_keys=True))
            raise SystemExit(0)
    if states != last:
        print(json.dumps(states, sort_keys=True), flush=True)
        last = states
    if time.monotonic() >= deadline:
        print(json.dumps({"timeout": states}, sort_keys=True))
        raise SystemExit(21)
    time.sleep(5)
