"""Adapt the archived Round 3 proxy for P-prefill and D-decode forcing."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import time


def patch_proxy(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    prefill_anchor = '    payload["max_tokens"] = 1\n    payload["min_tokens"] = 1\n'
    prefill_patch = '''    payload["max_tokens"] = 1
    payload["min_tokens"] = 1
    # Prefill samples one internal token. The decoder receives the original
    # full target list and independently streams the visible completion.
    targets = payload.get("teacher_forcing_token_ids")
    if targets is not None:
        if not targets:
            raise ValueError("teacher-forcing target list must be non-empty")
        payload["teacher_forcing_token_ids"] = targets[:1]
'''
    if prefill_patch not in source:
        if source.count(prefill_anchor) != 1:
            raise RuntimeError("Round 3 proxy prefill payload anchor missing or ambiguous")
        source = source.replace(prefill_anchor, prefill_patch, 1)

    response_anchor = '    response_json = response.json()\n    _exp2.emit(\'prefill_response_received\', request_id)\n'
    response_patch = '''    response_json = response.json()
    # Record the P-side first sampled token. The separately issued D request
    # keeps req_data unchanged and emits the full user-visible target sequence.
    forced_ids = req_data.get("teacher_forcing_token_ids")
    if forced_ids:
        choices = response_json.get("choices") or []
        actual_ids = choices[0].get("token_ids") if choices else None
        actual_first = actual_ids[0] if actual_ids else None
        exact_first = actual_first == forced_ids[0]
        _exp2.emit(
            "teacher_forcing_prefill_first_token",
            request_id,
            teacher_forcing_request_id=req_data.get("teacher_forcing_request_id"),
            expected_token_id=forced_ids[0],
            actual_token_id=actual_first,
            exact=exact_first,
        )
        if not exact_first:
            raise RuntimeError("P prefill first token differs from teacher-forcing target")
    _exp2.emit('prefill_response_received', request_id)
'''
    if response_patch not in source:
        if source.count(response_anchor) != 1:
            raise RuntimeError("Round 3 proxy prefill response anchor missing or ambiguous")
        source = source.replace(response_anchor, response_patch, 1)
    path.write_text(source, encoding="utf-8", newline="")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("proxy", type=Path, help="private copy of exp2_native_proxy.py")
    args = parser.parse_args()
    if not args.proxy.is_file():
        raise SystemExit(f"proxy source does not exist: {args.proxy}")
    backup = args.proxy.with_name(f"{args.proxy.name}.round4-backup-{time.time_ns()}")
    shutil.copy2(args.proxy, backup)
    before = hashlib.sha256(args.proxy.read_bytes()).hexdigest()
    patch_proxy(args.proxy)
    after = hashlib.sha256(args.proxy.read_bytes()).hexdigest()
    print({"backup": str(backup), "before_sha256": before, "after_sha256": after})


if __name__ == "__main__":
    main()
