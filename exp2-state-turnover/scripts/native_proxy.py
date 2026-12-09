"""Run one immutable pair through the pinned HUST proxy implementation."""

import argparse
import difflib
import os
from pathlib import Path
import shlex
import sys

from native_config import load_config


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one matching hunk for {before!r}")
    return source.replace(before, after, 1)


def fixed_proxy(source):
    source = replace_once(
        source, "import argparse\n", "import argparse\n\nfrom vllm import exp2_observation as _exp2\n",
    )
    source = replace_once(
        source, "return cached_tokens if isinstance(cached_tokens, int) else 0",
        "return cached_tokens if isinstance(cached_tokens, int) else None",
    )
    source = replace_once(
        source,
        '    prompt_tokens_details["cached_tokens"] = cached_tokens\n',
        '    prompt_tokens_details["prefill_cached_tokens"] = cached_tokens\n',
    )
    source = replace_once(
        source,
        "                            if update_cached_tokens_in_chunk(chunk_json, reported_prefiller_cached_tokens):\n"
        "                                chunk = encode_response_chunk(chunk_json, is_sse)\n"
        "                                if not choices:\n"
        "                                    yield chunk\n"
        "                                    continue\n",
        "                            if update_cached_tokens_in_chunk(chunk_json, reported_prefiller_cached_tokens):\n"
        "                                chunk = encode_response_chunk(chunk_json, is_sse)\n"
        "                            if not choices:\n"
        "                                yield chunk\n"
        "                                continue\n",
    )
    source = replace_once(
        source, "    is_initial_request: bool,\n) -> InstanceInfo:",
        "    is_initial_request: bool,\n    request_id: str | None = None,\n) -> InstanceInfo:",
    )
    source = replace_once(
        source, "    request_id = next_req_id()\n    pick_prefill",
        "    request_id = request_id or next_req_id()\n    pick_prefill",
    )
    source = replace_once(
        source,
        "        instance_info = await assign_instances(api, req_data, request_length, is_initial_request=True)",
        '        request_id = request.headers.get("X-Request-Id")\n'
        "        if request_id and (len(request_id) > 128 or not request_id.replace('-', '').replace('_', '').isalnum()):\n"
        '            return JSONResponse({"error": {"message": "Invalid X-Request-Id"}}, status_code=400)\n'
        "        instance_info = await assign_instances(\n"
        "            api, req_data, request_length, is_initial_request=True, request_id=request_id\n"
        "        )",
    )
    source = replace_once(
        source, "    pick_prefill = \"begin_request\" if is_initial_request else \"reserve_prefill_kv\"\n",
        "    _exp2.emit('proxy_request_arrival', request_id)\n"
        "    pick_prefill = \"begin_request\" if is_initial_request else \"reserve_prefill_kv\"\n",
    )
    source = replace_once(
        source, "        response = await send_request_to_service(\n",
        "        _exp2.emit('prefill_request_send', request_id)\n"
        "        response = await send_request_to_service(\n",
    )
    source = replace_once(
        source, "    kv_transfer_params = response_json.get(\"kv_transfer_params\", {})\n",
        "    _exp2.emit('prefill_response_received', request_id)\n"
        "    kv_transfer_params = response_json.get(\"kv_transfer_params\", {})\n",
    )
    source = replace_once(
        source, "        preopened_gen = stream_service_response(\n",
        "        _exp2.emit('decode_request_send', instance_info.request_id)\n"
        "        preopened_gen = stream_service_response(\n",
    )
    source = replace_once(
        source, "            preopened_first = await preopened_gen.__anext__()\n",
        "            preopened_first = await preopened_gen.__anext__()\n"
        "            _exp2.emit('decode_first_chunk_received', instance_info.request_id)\n",
    )
    source = replace_once(
        source, "            reported_prefiller_cached_tokens = instance_info.prefiller_cached_tokens\n",
        "            reported_prefiller_cached_tokens = instance_info.prefiller_cached_tokens\n"
        "            _exp2_first_token = False\n",
    )
    source = replace_once(
        source, "                        generated_token += content\n",
        "                        generated_token += content\n"
        "                        if not _exp2_first_token and (content or choice.get('token_ids')):\n"
        "                            _exp2_first_token = True\n"
        "                            _exp2.emit('decode_response_first_token', instance_info.request_id, token_origin='decode')\n"
        "                            _exp2.emit('proxy_first_token_forwarded', instance_info.request_id, token_origin='decode')\n",
    )
    source = replace_once(
        source,
        "            finally:\n                await _finish_instance(runtime, instance_info, release_prefill_kv=not released_kv)\n",
        "            finally:\n                _exp2.emit('proxy_request_finished', instance_info.request_id)\n"
        "                await _finish_instance(runtime, instance_info, release_prefill_kv=not released_kv)\n",
    )
    source = replace_once(
        source, "        return StreamingResponse(generate_stream(), media_type=media_type)",
        '        return StreamingResponse(\n'
        '            generate_stream(), media_type=media_type, headers={"X-Request-Id": instance_info.request_id}\n'
        '        )',
    )
    start = source.index('                        if stop_reason == "recomputed":\n')
    end = source.index("                        yield chunk\n", start)
    source = source[:start] + (
        '                        if stop_reason == "recomputed":\n'
        '                            raise RuntimeError("Decode backend requested recomputation")\n'
    ) + source[end:]
    for operation in ("add", "remove"):
        source = replace_once(source, f'@app.post("/instances/{operation}")\n', "")
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config_dir", type=Path)
    parser.add_argument("pair")
    parser.add_argument("source", type=Path)
    parser.add_argument("evidence", type=Path)
    options = parser.parse_args()
    cluster = load_config(options.config_dir, "cluster_config.yaml")
    topology = load_config(options.config_dir, cluster["topology"])
    pair = cluster["pairs"][options.pair]
    prefill = cluster["instances"][pair["prefill"]]
    decode = cluster["instances"][pair["decode"]]
    nodes = topology["nodes"]
    original = options.source.read_text(encoding="utf-8")
    patched = fixed_proxy(original)
    options.evidence.mkdir(parents=True, exist_ok=True)
    installed = options.evidence / "exp2_native_proxy.py"
    installed.write_text(patched, encoding="utf-8")
    diff = difflib.unified_diff(original.splitlines(keepends=True), patched.splitlines(keepends=True),
                                fromfile=options.source.name, tofile=installed.name)
    (options.evidence / "proxy.patch").write_text("".join(diff), encoding="utf-8")
    args = [
        sys.executable, str(installed),
        "--host", nodes[pair["proxy_node"]]["host_ip"], "--port", str(pair["proxy_port"]),
        "--prefiller-hosts", nodes[prefill["node"]]["host_ip"], "--prefiller-ports", str(prefill["http_port"]),
        "--decoder-hosts", nodes[decode["node"]]["host_ip"], "--decoder-ports", str(decode["http_port"]),
        "--max-retries", "0", "--workers", "1",
    ]
    (options.evidence / "launch_commands.txt").write_text(shlex.join(args) + "\n", encoding="utf-8")
    os.execv(sys.executable, args)


if __name__ == "__main__":
    main()
