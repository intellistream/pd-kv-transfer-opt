"""Apply the round-four per-token forcing patch to a private vLLM source tree.

The patch is intentionally limited to the OpenAI completion API and the v1
GPU sampler output. The model forward, attention, KV writes, and scheduler are
left on their normal path. Run once on each P/D runtime package directory.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import time


def replace_once(text: str, before: str, after: str, label: str) -> str:
    if after in text:
        return text
    count = text.count(before)
    if count != 1:
        raise RuntimeError(f"{label}: expected one source anchor, found {count}")
    return text.replace(before, after, 1)


def patch_protocol(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    source = replace_once(
        source,
        "    session_id: str | None = Field(\n",
        """    teacher_forcing_request_id: str | None = None
    teacher_forcing_token_ids: list[Annotated[int, Field(ge=0)]] | None = None

    session_id: str | None = Field(
""",
        "completion request fields",
    )
    source = replace_once(
        source,
        "        extra_args: dict[str, Any] = self.vllm_xargs if self.vllm_xargs else {}\n",
        """        extra_args: dict[str, Any] = self.vllm_xargs.copy() if self.vllm_xargs else {}
        if self.teacher_forcing_token_ids is not None:
            if self.teacher_forcing_request_id is None:
                raise ValueError("teacher_forcing_request_id is required with token IDs")
            if self.n != 1 or len(self.teacher_forcing_token_ids) != max_tokens:
                raise ValueError("teacher-forcing requires n=1 and token count == max_tokens")
            extra_args["teacher_forcing"] = {
                "request_id": self.teacher_forcing_request_id,
                "token_ids": self.teacher_forcing_token_ids,
            }
        elif self.teacher_forcing_request_id is not None:
            raise ValueError("teacher_forcing_token_ids is required with request ID")
""",
        "completion sampling parameter handoff",
    )
    path.write_text(source, encoding="utf-8", newline="")


def patch_gpu_runner(path: Path, *, ascend: bool = False) -> None:
    source = path.read_text(encoding="utf-8")
    hooks = (
        (
            "            sampler_output = self._sample(logits, spec_decode_metadata)\n\n        self._update_states_after_model_execute(\n",
            "            sampler_output = self._sample(logits, spec_decode_metadata)\n"
            "            self._round4_apply_teacher_forcing(sampler_output)\n\n"
            "        self._update_states_after_model_execute(\n",
        ),
        (
            "            sampler_output = self._sample(logits, spec_decode_metadata)\n\n"
            "        if self.need_accepted_tokens:",
            "            sampler_output = self._sample(logits, spec_decode_metadata)\n"
            "            self._round4_apply_teacher_forcing(sampler_output)\n\n"
            "        if self.need_accepted_tokens:",
        ),
    )
    for before, after in hooks:
        if after in source:
            break
        if source.count(before) == 1:
            source = source.replace(before, after, 1)
            break
    else:
        raise RuntimeError(f"{'Ascend' if ascend else 'GPU'} sampler hook not found")

    anchor = (
        "    def _sample(self, logits, spec_decode_metadata):\n"
        if ascend
        else "    def _sample(\n        self,\n        logits: torch.Tensor | None,\n"
    )
    method = """    def _round4_apply_teacher_forcing(self, sampler_output: SamplerOutput) -> None:
        # A monitor thread waits for final per-request device counter copies.
        import json as _round4_json
        import logging as _round4_logging
        from queue import Queue
        from threading import Thread
        if not hasattr(self, "_round4_tf_readback_queue"):
            readback_queue = self._round4_tf_readback_queue = Queue()
            def _round4_consume_readbacks():
                while True:
                    item = readback_queue.get()
                    if item is None:
                        return
                    request_id, host_count, event, expected_count = item
                    event.synchronize()
                    mismatch_count = int(host_count.item())
                    _round4_logging.getLogger("round4.teacher_forcing").warning(
                        "ROUND4_TF_INPUT_CHECK %s",
                        _round4_json.dumps({
                            "request_id": request_id,
                            "input_tokens_checked": expected_count,
                            "input_token_mismatches": mismatch_count,
                            "all_consumed_tokens_match": mismatch_count == 0,
                        }, sort_keys=True),
                    )
                    readback_queue.task_done()
            Thread(target=_round4_consume_readbacks, daemon=True).start()
        sampled = sampler_output.sampled_token_ids
        cursors = getattr(self, "_round4_tf_cursors", None)
        if cursors is None:
            cursors = self._round4_tf_cursors = {}
        stats = getattr(self, "_round4_tf_input_stats", None)
        if stats is None:
            stats = self._round4_tf_input_stats = {}
        for row, req_id in enumerate(self.input_batch.req_ids):
            if row >= sampled.shape[0]:
                break
            # Long-prompt chunk prefill produces a sampled placeholder that
            # Ascend later discards. Do not consume a target position for it.
            if bool(self.discard_request_mask.np[row]):
                continue
            req_state = self.requests.get(req_id)
            if req_state is None or req_state.sampling_params is None:
                continue
            extra = req_state.sampling_params.extra_args or {}
            spec = extra.get("teacher_forcing")
            if spec is None:
                continue
            targets = spec["token_ids"]
            position = cursors.get(req_id, 0)
            if position >= len(targets):
                raise RuntimeError(f"teacher-forcing target exhausted for {spec['request_id']} at {position}")
            if sampled.ndim > 1 and sampled.shape[1] != 1:
                raise RuntimeError("teacher-forcing requires speculative decoding to be disabled")
            if sampled.ndim == 1:
                sampled[row] = targets[position]
            else:
                sampled[row, 0] = targets[position]
            cursors[req_id] = position + 1
            if req_id not in stats:
                stats[req_id] = [0, torch.zeros((), dtype=torch.int32, device=self.device)]
            if position == len(targets) - 1:
                checks, device_mismatches = stats.pop(req_id)
                host_count = torch.empty((), dtype=torch.int32, pin_memory=True)
                host_count.copy_(device_mismatches, non_blocking=True)
                event = torch.npu.Event()
                event.record()
                self._round4_tf_readback_queue.put(
                    (spec["request_id"], host_count, event, checks)
                )
                cursors.pop(req_id, None)
                continue
            expected = self._round4_tf_check_next_input = getattr(
                self, "_round4_tf_check_next_input", {}
            )
            expected[req_id] = (targets[position], spec["request_id"])

    def _round4_verify_teacher_forcing_inputs(self, num_reqs, cu_num_tokens) -> None:
        stats = getattr(self, "_round4_tf_input_stats", {})
        expected_inputs = getattr(self, "_round4_tf_check_next_input", {})
        if not expected_inputs:
            return
        for row, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            expected = expected_inputs.pop(req_id, None)
            if expected is None:
                continue
            expected_token, _request_id = expected
            flat_index = int(cu_num_tokens[row]) - 1
            mismatch = (self.input_ids.gpu[flat_index] != expected_token).to(torch.int32)
            stats[req_id][0] += 1
            stats[req_id][1].add_(mismatch)

"""
    if method.strip() not in source:
        if source.count(anchor) != 1:
            raise RuntimeError("GPU runner sample method anchor is not unique")
        source = source.replace(anchor, method + anchor, 1)

    if ascend:
        prepare = "        self._prepare_input_ids(scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens)"
        if prepare in source:
            source = replace_once(source, prepare, prepare + "\n        self._round4_verify_teacher_forcing_inputs(num_reqs, cu_num_tokens)", "Ascend device inputs")
    if not ascend:
        prep = "    def _prepare_input_ids(\n"
        wrapper = """    def _prepare_input_ids(self, scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens):
        self._round4_prepare_input_ids_original(
            scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens
        )
        self._round4_verify_teacher_forcing_inputs(num_reqs, cu_num_tokens)

"""
        if wrapper.strip() not in source:
            if source.count(prep) != 1:
                raise RuntimeError("GPU runner input-preparation anchor is not unique")
            source = source.replace(prep, "    def _round4_prepare_input_ids_original(\n", 1)
            source = source.replace(
                "    def _round4_prepare_input_ids_original(\n", wrapper + prep, 1
            )
    path.write_text(source, encoding="utf-8", newline="")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", type=Path, help="private packages directory containing vllm/")
    args = parser.parse_args()
    package = args.packages / "vllm"
    protocol = package / "entrypoints/openai/completion/protocol.py"
    runner = package / "v1/worker/gpu_model_runner.py"
    ascend_runner = args.packages / "vllm_ascend/worker/model_runner_v1.py"
    if not protocol.is_file() or not runner.is_file() or not ascend_runner.is_file():
        raise SystemExit(f"incompatible vLLM package tree: {package}")
    backup = args.packages / f"round4-teacher-forcing-backup-{time.time_ns()}"
    backup.mkdir()
    for path in (protocol, runner, ascend_runner):
        target = backup / path.relative_to(args.packages)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (protocol, runner, ascend_runner)}
    patch_protocol(protocol)
    patch_gpu_runner(runner)
    patch_gpu_runner(ascend_runner, ascend=True)
    after = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (protocol, runner, ascend_runner)}
    print({"backup": str(backup), "before_sha256": before, "after_sha256": after})


if __name__ == "__main__":
    main()
