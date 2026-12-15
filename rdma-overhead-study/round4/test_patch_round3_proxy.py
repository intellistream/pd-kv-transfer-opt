import ast
from pathlib import Path

from patch_round3_proxy import patch_proxy


def test_proxy_slices_only_prefill_target_and_checks_first_token(tmp_path: Path) -> None:
    proxy = tmp_path / "exp2_native_proxy.py"
    proxy.write_text(
        '''def build_prefill_request(req_data):
    payload = req_data.copy()
    payload["max_tokens"] = 1
    payload["min_tokens"] = 1
    return payload

def assign_instances(req_data, response):
    response_json = response.json()
    _exp2.emit('prefill_response_received', request_id)
    kv_transfer_params = response_json.get("kv_transfer_params", {})
    req_data["kv_transfer_params"] = kv_transfer_params
    return req_data
''',
        encoding="utf-8",
    )
    patch_proxy(proxy)
    patched = proxy.read_text(encoding="utf-8")
    ast.parse(patched)
    assert 'payload["teacher_forcing_token_ids"] = targets[:1]' in patched
    assert 'actual_first == forced_ids[0]' in patched
    assert 'req_data["kv_transfer_params"] = kv_transfer_params' in patched
    patch_proxy(proxy)
    assert proxy.read_text(encoding="utf-8") == patched
