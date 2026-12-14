"""Oldest-ready admission across independent sessions with per-pair limits."""
from dataclasses import dataclass


@dataclass
class Session:
    identity: str
    pair: str
    ready_at: float
    round_index: int = 0
    previous_finished_ns: int | None = None
    prior_output_ids: list | None = None
    initial: bool = True


class FairAdmission:
    def __init__(self, sessions, per_pair=3, global_limit=12):
        self.sessions = {s.identity: s for s in sessions}
        if len(self.sessions) != len(sessions):
            raise ValueError("duplicate session identity")
        self.per_pair = per_pair
        self.global_limit = global_limit
        self.running = set()

    def admit(self, now):
        result = []
        counts = {}
        for sid in self.running:
            pair = self.sessions[sid].pair
            counts[pair] = counts.get(pair, 0) + 1
        ready = sorted((s for sid, s in self.sessions.items()
                        if sid not in self.running and s.ready_at <= now),
                       key=lambda s: (s.ready_at, s.identity))
        for state in ready:
            if len(self.running) == self.global_limit:
                break
            if counts.get(state.pair, 0) >= self.per_pair:
                continue
            self.running.add(state.identity)
            counts[state.pair] = counts.get(state.pair, 0) + 1
            result.append(state)
        return result

    def finish(self, identity, next_ready_at=None):
        self.running.remove(identity)
        if next_ready_at is None:
            return self.sessions.pop(identity)
        self.sessions[identity].ready_at = next_ready_at
        return self.sessions[identity]
