"""Add request observation to the pinned packages inside the experiment venv."""

import argparse
import ast
import difflib
from pathlib import Path
import shutil


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Could not locate a unique observation anchor {before!r}")
    return source.replace(before, after, 1)


def scheduler(source):
    changes = [
        (
            "            self.requests[request.request_id] = request\n",
            "            self.requests[request.request_id] = request\n"
            "            _exp2.phase('request_arrival', request.request_id, input_tokens=request.num_prompt_tokens)\n"
            "            _exp2.phase('queue_enter', request.request_id, input_tokens=request.num_prompt_tokens)\n",
        ),
        (
            "                    ) = self._get_local_prefix_cache_hit(request)\n",
            "                    ) = self._get_local_prefix_cache_hit(request)\n"
            "                    _exp2.phase('cache_lookup', request.request_id,\n"
            "                                cache_hit_tokens=num_new_local_computed_tokens)\n",
        ),
        (
            "                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS\n",
            "                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS\n"
            "                    _exp2.phase('wait_remote_kv_start', request.request_id,\n"
            "                                remote_cache_tokens=num_external_computed_tokens)\n",
        ),
        (
            "        return scheduler_output\n",
            "        if _exp2.enabled:\n"
            "            for _id, _count in num_scheduled_tokens.items():\n"
            "                _exp2.phase('scheduled', _id, step=self.current_step, scheduled_tokens=_count)\n"
            "        return scheduler_output\n",
        ),
        (
            "            if new_token_ids and self.structured_output_manager.should_advance(\n",
            "            if _exp2.enabled and new_token_ids:\n"
            "                _exp2.phase('token_generated', request.request_id, output_tokens=len(new_token_ids))\n"
            "            if new_token_ids and self.structured_output_manager.should_advance(\n",
        ),
        (
            "        assert request.is_finished()\n        self._free_request_blocks(request)\n",
            "        assert request.is_finished()\n"
            "        _exp2.phase('request_finished', request.request_id, status=request.status.name)\n"
            "        self._free_request_blocks(request)\n"
            "        _exp2.phase('kv_released', request.request_id, status=request.status.name)\n",
        ),
        (
            "        self.finished_recving_kv_req_ids.remove(request.request_id)\n",
            "        self.finished_recving_kv_req_ids.remove(request.request_id)\n"
            "        _exp2.phase('wait_remote_kv_end', request.request_id)\n"
            "        _exp2.phase('kv_ready', request.request_id, cache_ready_tokens=request.num_computed_tokens)\n",
        ),
        (
            "        for req_id in kv_connector_output.finished_recving or ():\n",
            "        for req_id in kv_connector_output.finished_recving or ():\n"
            "            _exp2.phase('all_required_ranks_complete', req_id)\n"
            "            _exp2.emit('transfer_completion_consumed', req_id)\n",
        ),
        (
            "                    reserved_blocks = self._inflight_prefill_reserved_blocks()\n\n"
            "                new_blocks = self.kv_cache_manager.allocate_slots(\n",
            "                    reserved_blocks = self._inflight_prefill_reserved_blocks()\n\n"
            "                _exp2.phase('kv_allocation_start', request.request_id)\n"
            "                new_blocks = self.kv_cache_manager.allocate_slots(\n",
        ),
        (
            "            \"Only running requests can be preempted\"\n        )\n",
            "            \"Only running requests can be preempted\"\n        )\n"
            "        _exp2.emit('request_preempted', request.request_id)\n",
        ),
        (
            "                if new_blocks is None:\n                    # The request cannot be scheduled.\n",
            "                _exp2.phase('kv_allocation_complete', request.request_id, allocated=new_blocks is not None)\n"
            "                if new_blocks is None:\n                    # The request cannot be scheduled.\n",
        ),
    ]
    for before, after in changes:
        source = replace_once(source, before, after)
    return source


def connector(source):
    changes = [
        (
            "        self.request_queue.put(trans_info)\n",
            "        _exp2.emit('transfer_queue_enter', request_id, rank_id=self.tp_rank)\n"
            "        self.request_queue.put(trans_info)\n",
        ),
        (
            "        ret = self.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)\n",
            "        if _exp2.enabled:\n"
            "            _trace_request_id = req_meta['request_id']\n"
            "            _trace_transfer = f'{_trace_request_id}:{self.tp_rank}:{session_id}:{time.monotonic_ns()}'\n"
            "            _trace_fields = dict(transfer_id=_trace_transfer, rank_id=self.tp_rank,\n"
            "                source_rank=self.tp_rank, destination_rank=self.tp_rank, logical_device_id=self.tp_rank,\n"
            "                source_node=remote_host, destination_node=get_ip(), block_count=num_local_blocks,\n"
            "                retry_count=None,\n"
            "                remote_request_id=remote_request_id, remote_session_id=session_id,\n"
            "                source_memory_type='device', destination_memory_type='device',\n"
            "                transport='ascend', descriptor_count=len(length_list),\n"
            "                transfer_bytes=sum(length_list))\n"
            "            _exp2.emit('transfer_api_enter', _trace_request_id, **_trace_fields)\n"
            "        ret = self.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)\n"
            "        if _exp2.enabled:\n"
            "            _exp2.emit('transfer_api_return', _trace_request_id, status=ret,\n"
            "                       error_code=ret if ret < 0 else None, **_trace_fields)\n",
        ),
        (
            "                self.task_tracker.update_done_task_count(request_id)\n                with self.proc_not_transfer_request_lock:\n",
            "                self.task_tracker.update_done_task_count(request_id)\n"
            "                _exp2.emit('transfer_rank_done', request_id, rank_id=self.tp_rank, failed=transfer_failed)\n"
            "                with self.proc_not_transfer_request_lock:\n",
        ),
        (
            "        return delay_free_blocks, dict(\n",
            "        _exp2.phase('kv_metadata_ready', request.request_id, block_count=sum(computed_block_lens))\n"
            "        return delay_free_blocks, dict(\n",
        ),
    ]
    for before, after in changes:
        source = replace_once(source, before, after)
    return source


def model_runner(source):
    before = (
        "            hidden_states = self._model_forward(\n"
        "                num_tokens_padded, input_ids, positions, intermediate_tensors, inputs_embeds, **model_kwargs\n"
        "            )\n"
    )
    source = replace_once(
        source, before,
        "            _exp2_forward = None\n"
        "            if _exp2.enabled:\n"
        "                _exp2_forward = _exp2.begin_forward(\n"
        "                    torch.npu, scheduler_output.num_scheduled_tokens, self.device.index\n"
        "                )\n" + before +
        "            if _exp2.enabled:\n"
        "                _exp2.finish_forward(_exp2_forward)\n",
    )
    return replace_once(
        source,
        "        profiling_chunk_config = self.ascend_config.scheduler_config.profiling_chunk_config\n"
        "        if profiling_chunk_config.enabled and profiling_chunk_config.need_timing:\n",
        "        if _exp2.enabled:\n"
        "            _exp2.collect_forwards()\n"
        "        profiling_chunk_config = self.ascend_config.scheduler_config.profiling_chunk_config\n"
        "        if profiling_chunk_config.enabled and profiling_chunk_config.need_timing:\n",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("packages", type=Path)
    parser.add_argument("artifact_dir", type=Path)
    args = parser.parse_args()
    root = args.packages
    artifacts = args.artifact_dir
    artifacts.mkdir(parents=True, exist_ok=True)
    changes = {
        "vllm/v1/core/sched/scheduler.py": scheduler,
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py": connector,
        "vllm_ascend/worker/model_runner_v1.py": model_runner,
    }
    patches = []
    results = {}
    for name, instrument in changes.items():
        current = root / name
        original = current.with_suffix(".py.exp2-original")
        source = (original if original.exists() else current).read_text(encoding="utf-8")
        tree = ast.parse(source)
        anchor = next(node.end_lineno for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom)))
        lines = source.splitlines(keepends=True)
        lines.insert(anchor, "\nfrom vllm import exp2_observation as _exp2\n")
        patched = instrument("".join(lines))
        ast.parse(patched)
        results[current] = (original, patched)
        patches.extend(difflib.unified_diff(
            source.splitlines(keepends=True), patched.splitlines(keepends=True), fromfile="a/" + name, tofile="b/" + name
        ))
    shutil.copyfile(Path(__file__).with_name("exp2_observation.py"), root / "vllm/exp2_observation.py")
    for current, (original, patched) in results.items():
        if not original.exists():
            shutil.copyfile(current, original)
        current.write_text(patched, encoding="utf-8")
    (artifacts / "instrumentation.patch").write_text("".join(patches), encoding="utf-8")


if __name__ == "__main__":
    main()
