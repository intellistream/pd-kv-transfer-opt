"""D-side DRAM lookup observation while preventing all offload load jobs."""

from functools import wraps


def observe_ready_chunks(connector, request, hbm_tokens):
    """Read all full local CPU-cache chunks without starting any transfer."""
    scheduler = getattr(connector, "connector_scheduler", None)
    if scheduler is None:
        return None
    manager = scheduler.manager
    if type(manager).__name__ != "CPUOffloadingManager":
        return None
    state = scheduler._req_status[request.request_id]
    groups = scheduler.config.kv_group_configs
    if len(groups) != 1 or groups[0].sliding_window_size_in_chunks is not None:
        return None
    from vllm.v1.kv_offload.base import LookupResult

    group = groups[0]
    chunk_tokens = group.tokens_per_chunk
    first = (hbm_tokens + chunk_tokens - 1) // chunk_tokens
    end = min(len(state.group_states[0].offload_keys),
              (request.num_prompt_tokens - 1) // chunk_tokens)
    ready, pending = [], []
    for index in range(first, end):
        key = state.group_states[0].offload_keys[index]
        status = manager.lookup(key, state.req_context)
        if status is LookupResult.HIT:
            ready.append(index)
        elif status in (LookupResult.HIT_PENDING, LookupResult.RETRY):
            pending.append(index)
    return {"tokens_per_chunk": chunk_tokens, "first_chunk": first, "end_chunk": end,
            "ready_chunk_indices": ready, "pending_chunk_indices": pending}


def instrument_lookup(original, emit):
    @wraps(original)
    def lookup_without_loading(self, request, num_computed_tokens):
        matched, asynchronous = original(self, request, num_computed_tokens)
        # Scheduler lookups may recur before allocation; each observation is
        # timestamped, and analysis must match the final selection, not sum them.
        chunks = (observe_ready_chunks(self, request, num_computed_tokens)
                  if matched is not None else None)
        emit(
            "dram_remote_only_lookup", request.request_id,
            hbm_computed_tokens=num_computed_tokens,
            dram_prefix_match_tokens=matched,
            dram_chunk_snapshot=chunks,
        )
        # A pending lookup must retain the original scheduler retry semantics.
        # Resolved matches are observable but never selected for a load.
        if matched is None:
            return None, False
        return 0, False

    return lookup_without_loading
