"""Add lightweight KV lifecycle evidence to a private copy of the A.1 packages."""

import argparse
import ast
import difflib
from pathlib import Path


def change(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one frozen instrumentation anchor: {before!r}")
    return source.replace(before, after)


def extend_observer(source):
    return change(source, '"experiment_id": "EXP2-A.1",', '"experiment_id": "EXP2-B",')


def extend_pool(source):
    imports = next(node.end_lineno for node in ast.parse(source).body
                   if isinstance(node, (ast.Import, ast.ImportFrom)))
    lines = source.splitlines(keepends=True)
    lines.insert(imports, "from vllm import exp2_observation as _exp2\n")
    source = "".join(lines)
    source = change(source, "        self.enable_kv_cache_events = enable_kv_cache_events\n",
                    "        self.enable_kv_cache_events = enable_kv_cache_events\n"
                    "        self.exp2_updates = []\n"
                    "        self.exp2_evicted = set()\n"
                    "        self.exp2_sample_ns = 0\n")
    source = change(source, "                self._maybe_evict_cached_block(block)\n"
                    "                assert block.ref_cnt == 0\n",
                    "                self._maybe_evict_cached_block(block, reason='capacity')\n"
                    "                assert block.ref_cnt == 0\n")
    source = change(source, "def _maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:",
                    "def _maybe_evict_cached_block(self, block: KVCacheBlock, reason='other') -> bool:")
    source = change(source,
                    "        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)\n",
                    "        self.cached_block_hash_to_block.insert(block_hash_with_group_id, block)\n"
                    "        if _exp2.enabled:\n"
                    "            self.exp2_updates.append(('store', block.block_id, block_hash_with_group_id.hex()))\n")
    source = change(source,
                    "        self._emit_block_removed_events(evicted_hashes)\n        return True\n",
                    "        self._emit_block_removed_events(evicted_hashes)\n"
                    "        if _exp2.enabled:\n"
                    "            for identity in evicted_hashes:\n"
                    "                last_copy = self.cached_block_hash_to_block.get_one_block(identity) is None\n"
                    "                self.exp2_updates.append(('evict', block.block_id, identity.hex(), last_copy, reason))\n"
                    "                if last_copy and reason == 'capacity':\n"
                    "                    self.exp2_evicted.add(identity)\n"
                    "        return True\n")
    source = change(source, '        logger.info("Successfully reset prefix cache")\n',
                    "        self.exp2_flush()\n"
                    "        self.exp2_evicted.clear()\n"
                    "        _exp2.phase('pool_reset', 'pool')\n"
                    '        logger.info("Successfully reset prefix cache")\n')
    return change(source, "    def get_num_free_blocks(self) -> int:\n", '''    def exp2_flush(self):
        if self.exp2_updates:
            _exp2.phase("pool_delta", "pool", changes=self.exp2_updates)
            self.exp2_updates.clear()

    def exp2_sample(self):
        now = _exp2.time.monotonic_ns()
        if now - self.exp2_sample_ns < 1_000_000_000:
            return
        self.exp2_sample_ns = now
        idle_valid = sum(
            block.ref_cnt == 0 and not block.is_null
            and (block.block_hash is not None or block.block_id in self.cached_block_hashes_by_block)
            for block in self.blocks
        )
        free = self.get_num_free_blocks()
        _exp2.phase("pool_sample", "pool", capacity_blocks=self.num_gpu_blocks - 1,
                    active_blocks=self.num_gpu_blocks - free - 1, idle_valid_blocks=idle_valid,
                    free_blocks=free)

    def exp2_lookup(self, request, cache_hit_tokens):
        hashes = request.block_hashes
        group_prefix = tuple(getattr(self, "exp2_groups", (0,)))
        missing_previously_evicted = []
        present_after_prefix = []
        for group in group_prefix:
            for index, value in enumerate(hashes):
                identity = make_block_hash_with_group_id(value, group)
                found = self.cached_block_hash_to_block.get_one_block(identity) is not None
                if found and index * self.exp2_block_tokens >= cache_hit_tokens:
                    present_after_prefix.append(index)
                if not found and identity in self.exp2_evicted:
                    missing_previously_evicted.append(index)
        _exp2.phase("block_lookup", request.request_id, cache_hit_tokens=cache_hit_tokens,
                    hash_block_tokens=self.exp2_block_tokens,
                    logical_hashes=[identity.hex() for identity in hashes],
                    resident_beyond_contiguous_hit=present_after_prefix,
                    evicted_and_missing=missing_previously_evicted)

    def get_num_free_blocks(self) -> int:
''')


def extend_scheduler(source):
    source = change(source, "from vllm import exp2_observation as _exp2\n",
                    "from vllm import exp2_observation as _exp2\n"
                    "from array import array as _exp2_array\n"
                    "from hashlib import sha256 as _exp2_sha256\n")
    request_arrival = "            _exp2.phase('request_arrival', request.request_id, input_tokens=request.num_prompt_tokens)\n"
    source = change(source, request_arrival, '''            if _exp2.enabled and request.prompt_token_ids is not None:
                _exp2.phase('request_arrival', request.request_id, input_tokens=request.num_prompt_tokens,
                            input_sha256=_exp2_sha256(_exp2_array("I", request.prompt_token_ids)).hexdigest())
''')
    lookup = "                # Record at admission so unscheduled lookups are not counted.\n"
    source = change(source, lookup, lookup + '''                if _exp2.enabled and did_prefix_cache_lookup:
                    pool = self.kv_cache_manager.block_pool
                    pool.exp2_block_tokens = self.block_size
                    pool.exp2_lookup(request, num_new_local_computed_tokens)
''')
    end = "        return scheduler_output\n"
    source = change(source, end, '''        if _exp2.enabled:
            self.kv_cache_manager.block_pool.exp2_flush()
            self.kv_cache_manager.block_pool.exp2_sample()
        return scheduler_output
''')
    return source


def extend_connector(source):
    send = "            _exp2.emit('transfer_api_enter', _trace_request_id, **_trace_fields)\n"
    return change(source, send, '''            _trace_fields.update(
                decode_block_ids=local_block_ids, prefill_block_ids=remote_block_ids,
            )
''' + send)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    changes = {
        "vllm/exp2_observation.py": extend_observer,
        "vllm/v1/core/block_pool.py": extend_pool,
        "vllm/v1/core/sched/scheduler.py": extend_scheduler,
        "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py": extend_connector,
    }
    diffs = []
    for filename, instrument in changes.items():
        path = args.packages / filename
        source = path.read_text(encoding="utf-8")
        updated = instrument(source)
        ast.parse(updated, filename=filename)
        temp = path.with_suffix(".exp2b-new")
        temp.write_text(updated, encoding="utf-8")
        temp.replace(path)
        diffs.extend(difflib.unified_diff(
            source.splitlines(keepends=True), updated.splitlines(keepends=True),
            fromfile="a/" + filename, tofile="b/" + filename,
        ))
    args.evidence.write_text("".join(diffs), encoding="utf-8")


if __name__ == "__main__":
    main()
