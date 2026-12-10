"""Block-granular source selection for the dual-path experiment.

All sizes are per rank.  Callers must establish that the P-side block list
covers the complete remote span before setting ``remote_available``.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Decision:
    local_blocks: int
    remote_blocks: int
    local_finish: float
    remote_finish: float


def choose(policy, total_blocks, local_hit_blocks, *, bytes_per_block,
           local_bytes_per_s, remote_bytes_per_s, now, local_available,
           remote_available_at, p_ready_at, remote_available):
    """Choose a contiguous local prefix and remote suffix.

    Times use the same monotonic clock; bandwidth is effective payload bytes/s.
    Queue availability includes previously submitted transfers. P readiness is
    an observed timestamp, not an assumption about an unfinished prefill.
    """
    if policy not in {"remote-only", "local-first", "bandwidth-aware"}:
        raise ValueError("unknown policy")
    if (not isinstance(total_blocks, int) or not isinstance(local_hit_blocks, int)
            or not 0 <= local_hit_blocks <= total_blocks or bytes_per_block <= 0):
        raise ValueError("invalid block counts")
    numbers = (local_bytes_per_s, remote_bytes_per_s, now, local_available,
               remote_available_at, p_ready_at)
    if not all(math.isfinite(v) for v in numbers):
        raise ValueError("times and bandwidths must be finite")
    if local_bytes_per_s <= 0 or remote_bytes_per_s <= 0:
        raise ValueError("effective bandwidth must be positive")
    local_start = max(now, local_available)
    remote_start = max(now, remote_available_at, p_ready_at)
    if not remote_available and total_blocks:
        if policy == "remote-only" or local_hit_blocks < total_blocks:
            raise ValueError("P-side coverage is insufficient for the required KV")
        local = total_blocks
    elif policy == "remote-only":
        local = 0
    elif policy == "local-first":
        local = local_hit_blocks
    else:
        # The relaxed minimum is where the paths finish together. Check its
        # adjacent whole-block solutions and both boundaries, including cases
        # where one path is not used and therefore has no completion deadline.
        bh = local_bytes_per_s / bytes_per_block
        br = remote_bytes_per_s / bytes_per_block
        balance = (total_blocks + br * (remote_start - local_start)) / (1 + br / bh)
        candidates = {0, local_hit_blocks}
        for x in (math.floor(balance), math.ceil(balance)):
            candidates.add(max(0, min(local_hit_blocks, x)))

        def score(x):
            h_end = local_start + x / bh if x else now
            r_end = remote_start + (total_blocks - x) / br if x < total_blocks else now
            return max(h_end, r_end), -x

        local = min(candidates, key=score)
    remote = total_blocks - local
    return Decision(local, remote,
                    local_start + local * bytes_per_block / local_bytes_per_s if local else now,
                    remote_start + remote * bytes_per_block / remote_bytes_per_s if remote else now)
