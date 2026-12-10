"""Apply the minimal EXP2-C.2 split-load and completion patch to MultiConnector."""

import argparse
import ast
import difflib
import sys
from pathlib import Path


MARKER = "# EXP2-C.2: split local-DRAM and remote prefixes"


def replace(source: str, target: str, update: str) -> str:
    count = source.count(target)
    if count != 1:
        raise ValueError(f"unexpected anchor count {count}: {target[:120]!r}")
    return source.replace(target, update, 1)


def patch(source: str) -> str:
    if MARKER in source:
        return source

    source = replace(source, '''@dataclass
class MultiKVConnectorMetadata(KVConnectorMetadata):
    metadata: tuple[KVConnectorMetadata, ...]
    extra_async_saves: dict[str, int] | None = None
''', '''@dataclass
class MultiKVConnectorMetadata(KVConnectorMetadata):
    metadata: tuple[KVConnectorMetadata, ...]
    extra_async_saves: dict[str, int] | None = None
    # EXP2-C.2: selected child indices for each request. These are published
    # once, when the split is decided, so a release-only acknowledgement from
    # a child that was not selected cannot satisfy a local or remote load.
    load_connectors: dict[str, tuple[int, ...]] | None = None
''')

    source = replace(source, '''    The current logic is:
    - Load KV from the first connector that advertises available tokens from
      get_num_new_matched_tokens(), based on the order in the config.
    - Save to all connectors.
''', '''    Loads are split into consecutive token ranges in child order. Each child
    is queried at the end of the already claimed prefix, so a local offload hit
    can cover the prefix and the remaining suffix can come from remote KV.
    A request is ready only after every selected loader for that request has
    completed on the current worker. Save operations still fan out to all
    children.
''')

    source = replace(source, '''        # A mapping from request id to the index of the connector chosen to
        # load the request from (if any).
        self._requests_to_connector: dict[str, int] = {}

        # Keeps track of *additional* remaining async saves (beyond 1) to be
        # finished per request. Not needed for async loads since we only allow
        # a single connector to load.
''', '''        # EXP2-C.2: request -> ((child index, token count), ...). Child index
        # order is also the order of the consecutive token ranges.
        self._requests_to_connector: dict[
            str, tuple[tuple[int, int], ...]
        ] = {}
        # Selections are sent to worker-side MultiConnector instances once.
        self._pending_load_connectors: dict[str, tuple[int, ...]] = {}
        # Worker-side state. A release-only acknowledgement from an unselected
        # child is ignored while any selected loader remains outstanding.
        self._expected_load_connectors: dict[str, set[int]] = {}
        self._completed_load_connectors: set[str] = set()

        # Keeps track of *additional* remaining async saves (beyond 1) to be
        # finished per request.
''')

    source = replace(source, '''        if connector_metadata.extra_async_saves:
            self._extra_async_saves.update(connector_metadata.extra_async_saves)
        for c, cm in zip(self._connectors, connector_metadata.metadata):
''', '''        if connector_metadata.extra_async_saves:
            self._extra_async_saves.update(connector_metadata.extra_async_saves)
        if connector_metadata.load_connectors:
            for req_id, connector_indices in connector_metadata.load_connectors.items():
                expected = set(connector_indices)
                if not expected:
                    raise ValueError("A published load must select at least one connector")
                self._expected_load_connectors[req_id] = expected
                self._completed_load_connectors.discard(req_id)
        for c, cm in zip(self._connectors, connector_metadata.metadata):
''')

    old_get_finished = '''    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        finished_sending: set[str] = set()
        finished_recving: set[str] = set()
        for c in self._connectors:
            sending, recving = c.get_finished(finished_req_ids)
            if not recving and not sending:
                continue
            # Aggregate finished recving request ids.
            finished_recving.update(recving or ())
            # Aggregate finished sending request ids - only include
            # once we've drained the "extra" count (for cases where
            # more than one connector is async-saving the same request).
            for req_id in sending or ():
                extra_pending = self._extra_async_saves.get(req_id)
                if extra_pending is None:
                    finished_sending.add(req_id)
                    continue
                assert extra_pending > 0
                if extra_pending == 1:
                    del self._extra_async_saves[req_id]
                else:
                    self._extra_async_saves[req_id] = extra_pending - 1

        return finished_sending or None, finished_recving or None
'''
    new_get_finished = '''    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        finished_sending: set[str] = set()
        finished_recving: set[str] = set()
        for connector_index, c in enumerate(self._connectors):
            sending, recving = c.get_finished(finished_req_ids)
            for req_id in sending or ():
                extra_pending = self._extra_async_saves.get(req_id)
                if extra_pending is None:
                    finished_sending.add(req_id)
                    continue
                assert extra_pending > 0
                if extra_pending == 1:
                    del self._extra_async_saves[req_id]
                else:
                    self._extra_async_saves[req_id] = extra_pending - 1

            for req_id in recving or ():
                expected = self._expected_load_connectors.get(req_id)
                if expected is None:
                    if req_id in self._completed_load_connectors:
                        continue
                    # Mooncake may emit a zero-byte acknowledgement solely to
                    # release prefill resources. With no local load selected,
                    # retain the original release-only behaviour.
                    _exp2.emit("kv_release_only_recving", req_id,
                               connector=type(c).__name__)
                    finished_recving.add(req_id)
                    continue
                if connector_index not in expected:
                    _exp2.emit("kv_nonselected_recving_ignored", req_id,
                               connector=type(c).__name__)
                    continue
                expected.remove(connector_index)
                _exp2.emit("kv_child_recving_finished", req_id,
                           connector=type(c).__name__,
                           remaining_connectors=len(expected))
                if not expected:
                    self._completed_load_connectors.add(req_id)
                    finished_recving.add(req_id)
                    _exp2.emit("kv_load_ready", req_id)

        for req_id in finished_req_ids:
            self._expected_load_connectors.pop(req_id, None)
            self._completed_load_connectors.discard(req_id)

        return finished_sending or None, finished_recving or None
'''
    source = replace(source, old_get_finished, new_get_finished)

    old_get_num = '''    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        to_return = (0, False)
        for i, c in enumerate(self._connectors):
            toks, load_async = c.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
            # If there is a connector still looking up the matches,
            # we return None to indicate that we are not done yet.
            if toks is None:
                return (None, False)
            # The first connector that has new matched tokens will be assigned
            # to this request.
            if to_return[0] == 0 and toks > 0:
                self._requests_to_connector[request.request_id] = i
                to_return = (toks, load_async)
        return to_return
'''
    new_get_num = '''    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        selections: list[tuple[int, int]] = []
        load_async_flags: list[bool] = []
        claimed_tokens = 0
        for connector_index, c in enumerate(self._connectors):
            # Connector order defines consecutive token ranges. A local-DRAM
            # prefix therefore advances Mooncake to request only its suffix.
            tokens, load_async = c.get_num_new_matched_tokens(
                request, num_computed_tokens + claimed_tokens
            )
            if tokens is None:
                return None, False
            if tokens < 0:
                raise ValueError("A KV connector returned a negative match count")
            if tokens:
                selections.append((connector_index, tokens))
                load_async_flags.append(load_async)
                _exp2.emit(
                    "kv_load_planned",
                    request.request_id,
                    connector=type(c).__name__,
                    connector_index=connector_index,
                    token_offset=claimed_tokens,
                    token_count=tokens,
                    load_async=load_async,
                )
                claimed_tokens += tokens

        if not selections:
            self._requests_to_connector.pop(request.request_id, None)
            self._pending_load_connectors.pop(request.request_id, None)
            return 0, False

        if not any(load_async_flags):
            raise RuntimeError("EXP2-C.2 split loads require asynchronous connectors")
        self._requests_to_connector[request.request_id] = tuple(selections)
        self._pending_load_connectors[request.request_id] = tuple(
            connector_index for connector_index, _ in selections
        )
        return claimed_tokens, True
'''
    source = replace(source, old_get_num, new_get_num)

    old_update = '''    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        chosen_connector = self._requests_to_connector.get(request.request_id, -1)
        for i, c in enumerate(self._connectors):
            if i == chosen_connector:
                # Forward call to the chosen connector (if any).
                c.update_state_after_alloc(request, blocks, num_external_tokens)
                _exp2.emit("kv_load_selected", request.request_id,
                           connector=type(c).__name__, selected_tokens=num_external_tokens)
            else:
                # Other connectors still receive the request's real blocks
                c.update_state_after_alloc(request, blocks, 0)
'''
    new_update = '''    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        selections = self._requests_to_connector.get(request.request_id, ())
        if num_external_tokens == 0:
            # The scheduler can probe allocation with zero external tokens even
            # after lookup found candidates. That step loads nothing locally,
            # so discard the stale plan; a later lookup can select it again.
            self._requests_to_connector.pop(request.request_id, None)
            self._pending_load_connectors.pop(request.request_id, None)
            for c in self._connectors:
                c.update_state_after_alloc(request, blocks, 0)
            return
        selected = dict(selections)
        expected_total = sum(token_count for _, token_count in selections)
        if selections and expected_total != num_external_tokens:
            raise RuntimeError(
                "External token allocation differs from the split load plan: "
                f"{num_external_tokens} != {expected_total}"
            )
        for connector_index, c in enumerate(self._connectors):
            token_count = selected.get(connector_index, 0)
            # Every child receives the real allocated blocks. A selected child
            # loads exactly its disjoint token range, while others receive zero.
            c.update_state_after_alloc(request, blocks, token_count)
            if token_count:
                _exp2.emit("kv_load_selected", request.request_id,
                           connector=type(c).__name__, selected_tokens=token_count)
'''
    source = replace(source, old_update, new_update)

    source = replace(source, '''        metadata = MultiKVConnectorMetadata(
            metadata=tuple(
                c.build_connector_meta(scheduler_output) for c in self._connectors
            )
        )
        if self._extra_async_saves:
''', '''        metadata = MultiKVConnectorMetadata(
            metadata=tuple(
                c.build_connector_meta(scheduler_output) for c in self._connectors
            )
        )
        if self._pending_load_connectors:
            metadata.load_connectors = self._pending_load_connectors
            self._pending_load_connectors = {}
        if self._extra_async_saves:
''')

    source = replace(source, '''        self._requests_to_connector.pop(request.request_id, None)

        return async_saves > 0, kv_txfer_params
''', '''        self._requests_to_connector.pop(request.request_id, None)
        self._pending_load_connectors.pop(request.request_id, None)

        return async_saves > 0, kv_txfer_params
''')

    source = source.rstrip() + "\n\n" + MARKER + "\n"
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--patch", type=Path)
    args = parser.parse_args()
    original = args.source.read_text(encoding="utf-8")
    edited = patch(original)
    ast.parse(edited, filename=str(args.source))
    if edited != original:
        args.source.write_text(edited, encoding="utf-8")
    if args.patch:
        args.patch.write_text(
            "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    edited.splitlines(keepends=True),
                    "a/multi_connector.py",
                    "b/multi_connector.py",
                )
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
