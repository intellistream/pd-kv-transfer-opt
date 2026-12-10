"""D-side experiment policy over the C.2 split-load completion barrier."""
import json
import math
import os
import time

from vllm import exp2_observation as trace
from exp2c2_multi_connector import MultiConnector as C2MultiConnector
from policy import choose


BLOCK_TOKENS = 128
BYTES_PER_BLOCK_RANK = 96 * 128 * 1024


class _RemoteBlocks:
    """Give Mooncake only the explicitly selected destination block range."""
    def __init__(self, blocks, first, end):
        self._blocks = blocks
        self._first = first
        self._end = end

    def get_unhashed_block_ids_all_groups(self):
        if len(self._blocks.blocks) != 1:
            raise RuntimeError("dual-path experiment supports one attention group")
        group = self._blocks.blocks[0]
        selected = group[self._first:self._end]
        if (len(selected) != self._end - self._first
                or any(block.is_null or block.block_hash is not None for block in selected)):
            raise RuntimeError("Mooncake destination range is unavailable or already cached")
        return [[block.block_id for block in selected]]

    def get_block_ids(self):
        return self._blocks.get_block_ids()


class MultiConnector(C2MultiConnector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dual_plans = {}
        self._dual_local_available = 0.0
        self._dual_remote_available = 0.0
        self._dual_role = os.environ.get("EXP2_TRACE_ROLE")
        self._dual_policy = os.environ.get("DUAL_PATH_POLICY", "")
        self._dual_bandwidth = None
        self._dual_generation = None
        if self._dual_role == "decode":
            if len(self._connectors) != 2:
                raise RuntimeError("dual-path experiment requires exactly two connectors")
            self._refresh_policy()

    def _refresh_policy(self):
        # The controller changes this file atomically only after a full drain.
        # This keeps the same services, HBM sizing and operator in all arms.
        path = os.environ.get("DUAL_PATH_POLICY_FILE")
        if path:
            with open(path, encoding="utf-8") as handle:
                config = json.load(handle)
            generation = config["generation"]
            if generation == self._dual_generation:
                return
            if self._dual_plans:
                raise RuntimeError("policy changed while a load plan was pending")
            self._dual_policy = config["policy"]
            self._dual_bandwidth = config.get("bandwidth")
            self._dual_generation = generation
            self._dual_local_available = self._dual_remote_available = 0.0
        if self._dual_policy not in {"remote-only", "local-first", "bandwidth-aware"}:
            raise RuntimeError("D-side policy missing")
        if self._dual_policy == "bandwidth-aware":
            if self._dual_bandwidth is None:
                with open(os.environ["DUAL_PATH_BANDWIDTH_JSON"], encoding="utf-8") as handle:
                    self._dual_bandwidth = json.load(handle)
            if self._dual_bandwidth.get("sources") != ["remote-only", "local-first"]:
                raise RuntimeError("bandwidth estimates must originate from A and B")

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = request.kv_transfer_params or {}
        if self._dual_role != "decode" or not params.get("do_remote_prefill"):
            # Same-request preemption recovery and P-side behavior stay native.
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        self._refresh_policy()
        local_connector, remote_connector = self._connectors
        local_types = {cls.__name__ for cls in type(local_connector).__mro__}
        remote_types = {cls.__name__ for cls in type(remote_connector).__mro__}
        if ("OffloadingConnector" not in local_types
                or not remote_types.intersection({"MooncakeConnector", "MooncakeConnectorV1"})):
            raise RuntimeError(f"unexpected connector ordering: {local_types}, {remote_types}")
        local_hit, local_async = local_connector.get_num_new_matched_tokens(
            request, num_computed_tokens)
        if local_hit is None:
            return None, False
        total_tokens, remote_async = remote_connector.get_num_new_matched_tokens(
            request, num_computed_tokens)
        if total_tokens is None:
            return None, False
        if not total_tokens:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        if num_computed_tokens % BLOCK_TOKENS or local_hit % BLOCK_TOKENS:
            raise RuntimeError("KV hit boundary must be block aligned")
        total_blocks = math.ceil(total_tokens / BLOCK_TOKENS)
        local_blocks = min(local_hit // BLOCK_TOKENS, total_blocks)
        remote_ids = params.get("remote_block_ids") or ()
        end_block = num_computed_tokens // BLOCK_TOKENS + total_blocks
        valid_remote = (
            params.get("remote_block_size") == BLOCK_TOKENS
            and len(remote_ids) == 1 and len(remote_ids[0]) >= end_block
            and all(remote_ids[0][num_computed_tokens // BLOCK_TOKENS:end_block])
            and all(params.get(key) for key in
                    ("remote_engine_id", "remote_host", "remote_port", "remote_request_id"))
        )
        now = time.monotonic()
        bandwidth = self._dual_bandwidth or {"h2d_bytes_per_s": 1.0, "rdma_bytes_per_s": 1.0}
        decision = choose(self._dual_policy, total_blocks, local_blocks,
                          bytes_per_block=BYTES_PER_BLOCK_RANK,
                          local_bytes_per_s=bandwidth["h2d_bytes_per_s"],
                          remote_bytes_per_s=bandwidth["rdma_bytes_per_s"],
                          now=now, local_available=self._dual_local_available,
                          remote_available_at=self._dual_remote_available,
                          p_ready_at=now, remote_available=bool(valid_remote))
        local_count = min(decision.local_blocks * BLOCK_TOKENS, total_tokens)
        remote_count, remote_async = remote_connector.get_num_new_matched_tokens(
            request, num_computed_tokens + local_count)
        if remote_count != total_tokens - local_count:
            raise RuntimeError("remote token range changed during source selection")
        selections = tuple((idx, count) for idx, count in ((0, local_count), (1, remote_count)) if count)
        if (local_count and not local_async) or (remote_count and not remote_async):
            raise RuntimeError("dual-path loading requires asynchronous connectors")
        self._requests_to_connector[request.request_id] = selections
        self._pending_load_connectors[request.request_id] = tuple(i for i, _ in selections)
        self._dual_plans[request.request_id] = (num_computed_tokens, total_tokens,
                                                local_count, decision)
        offset = 0
        for index, count in selections:
            trace.emit("kv_load_planned", request.request_id,
                       connector=type(self._connectors[index]).__name__,
                       connector_index=index, token_offset=offset,
                       token_count=count, load_async=True)
            offset += count
        trace.emit("dual_path_plan", request.request_id, policy=self._dual_policy,
                   hbm_tokens=num_computed_tokens, total_tokens=total_tokens,
                   local_hit_tokens=local_hit, h2d_tokens=local_count,
                   rdma_tokens=remote_count, remote_coverage_verified=bool(valid_remote),
                   h2d_available_at=self._dual_local_available,
                   rdma_available_at=self._dual_remote_available, p_ready_at=now,
                   predicted_h2d_finish=decision.local_finish,
                   predicted_rdma_finish=decision.remote_finish)
        return total_tokens, True

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        plan = self._dual_plans.pop(request.request_id, None)
        if plan is None or num_external_tokens == 0:
            return super().update_state_after_alloc(request, blocks, num_external_tokens)
        start, total, local, decision = plan
        if num_external_tokens != total:
            raise RuntimeError("allocated token count differs from dual-path plan")
        if local:
            self._dual_local_available = max(self._dual_local_available, decision.local_finish)
        if total > local:
            self._dual_remote_available = max(self._dual_remote_available, decision.remote_finish)
        # C.2 forwards the same blocks to both children. Pass Mooncake a view
        # containing only the remote suffix while keeping the complete block
        # list for its alignment metadata and the offload child's local prefix.
        remote = self._connectors[1]
        original = remote.update_state_after_alloc
        first = (start + local) // BLOCK_TOKENS
        end = math.ceil((start + total) / BLOCK_TOKENS)
        def update(req, real_blocks, n):
            return original(req, _RemoteBlocks(real_blocks, first, end) if n else real_blocks, n)
        remote.update_state_after_alloc = update
        try:
            return super().update_state_after_alloc(request, blocks, num_external_tokens)
        finally:
            remote.update_state_after_alloc = original
