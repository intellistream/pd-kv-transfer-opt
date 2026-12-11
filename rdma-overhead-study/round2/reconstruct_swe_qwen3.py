"""Re-render archived SWE-TaskFlow requests with the pinned Qwen3 tokenizer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

CONTEXT = 131072
BLOCK = 128


def load_reconstructor(source, tokenizer):
    path = source / "scripts" / "reconstruct_requests.py"
    spec = importlib.util.spec_from_file_location("swe_reconstruct", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Verify the pinned model files against the manifest before this program runs.
    names = ("tokenizer.json", "tokenizer_config.json", "config.json")
    module.HASHES = {name: hashlib.sha256((tokenizer / name).read_bytes()).hexdigest()
                     for name in names}
    module.LIMIT = CONTEXT
    module.TP = 1
    base = module.Renderer

    class Qwen3Renderer(base):
        def __init__(self, _directory):
            super().__init__(tokenizer)

        def render(self, messages, tools, generate=True):
            return self.template.render(messages=messages, tools=tools,
                                        add_generation_prompt=generate,
                                        enable_thinking=False)

    module.Renderer = Qwen3Renderer
    original_observed_output = module.observed_output

    def qwen3_observed_output(renderer, items, normalized):
        actual, _, text_tokens, tool_tokens, reasoning_tokens = original_observed_output(
            renderer, items, normalized
        )
        if not normalized:
            return actual, 0, text_tokens, tool_tokens, reasoning_tokens
        # Qwen3 inserts an empty thinking section in a generation prompt, but
        # its rendering of prior assistant messages depends on the last user
        # message. Count the visible assistant suffix after that header.
        dummy = [{"role": "user", "content": ""}]
        prefix = renderer.render(dummy, [], False) + "<|im_start|>assistant\n"
        rendered = renderer.render(dummy + normalized, [], False)
        if not rendered.startswith(prefix):
            raise ValueError("Qwen3 assistant output did not follow the expected header")
        suffix = rendered[len(prefix):].removeprefix("<think>\n\n</think>\n\n")
        suffix = suffix.removesuffix("<|im_end|>\n")
        return actual, len(renderer.ids(suffix)), text_tokens, tool_tokens, reasoning_tokens

    module.observed_output = qwen3_observed_output
    return module


def reconstruct_part(source, tokenizer, selected, directory):
    module = load_reconstructor(source, tokenizer)
    # The upstream worker writes only to its own new output directory.
    module.process_group(source, selected, directory)
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--existing-processed", type=Path)
    parser.add_argument("--existing-source", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    marker = args.tokenizer / ".rdma-study-model-ready.json"
    identity = json.loads(marker.read_text())
    if identity != {"repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"}:
        raise ValueError("the Qwen3 tokenizer has not been verified at the pinned revision")
    manifest = json.loads((Path(__file__).parent / "model_manifest.json").read_text())
    for entry in manifest["files"]:
        if entry["name"] not in {"tokenizer.json", "tokenizer_config.json", "config.json"}:
            continue
        data = (args.tokenizer / entry["name"]).read_bytes()
        if len(data) != entry["size"]:
            raise ValueError("tokenizer file size differs from pinned source")
        if entry["kind"] == "sha256":
            actual = hashlib.sha256(data).hexdigest()
        else:
            actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != entry["digest"]:
            raise ValueError("tokenizer file hash differs from pinned source")
    selected = json.loads((args.source / "sample_manifest.json").read_bytes())["selected"]
    prefix_count = 0
    if bool(args.existing_processed) != bool(args.existing_source):
        raise ValueError("reuse requires both the existing source and processed data")
    if args.existing_processed:
        previous = json.loads((args.existing_source / "sample_manifest.json").read_bytes())["selected"]
        old_identity = json.loads((args.existing_processed / "identity.json").read_text())
        if (old_identity["model"] != identity or old_identity["context_tokens"] != CONTEXT
                or old_identity["tensor_parallel_size"] != 1):
            raise ValueError("existing reconstruction uses a different model or context")
        for current, old in zip(selected, previous, strict=False):
            if (current["selection_position"], current["raw_sha256"]) != (
                    old["selection_position"], old["raw_sha256"]):
                raise ValueError("existing trajectory prefix differs from the new source")
        prefix_count = len(previous)
        if old_identity["sampled_independent_trajectories"] != prefix_count or len(selected) < prefix_count:
            raise ValueError("existing reconstruction is incomplete")
    remaining = selected[prefix_count:]
    groups = [remaining[i:i + 4] for i in range(0, len(remaining), 4)]
    with tempfile.TemporaryDirectory(prefix=".qwen3-parts-", dir=args.output) as tmp:
        parts = [Path(tmp) / str(i) for i in range(len(groups))]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(reconstruct_part, args.source, args.tokenizer, group, part)
                    for group, part in zip(groups, parts, strict=True)]
            for job in jobs:
                job.result()
        for name in ("requests.jsonl.zst", "replay_eligible.jsonl.zst"):
            with (args.output / name).open("xb") as dest:
                if args.existing_processed:
                    with (args.existing_processed / name).open("rb") as previous:
                        while chunk := previous.read(1024 * 1024):
                            dest.write(chunk)
                for part in parts:
                    with (part / name).open("rb") as source:
                        while chunk := source.read(1024 * 1024):
                            dest.write(chunk)
        for name in ("sessions.jsonl", "request_metrics.jsonl"):
            with (args.output / name).open("xb") as dest:
                if args.existing_processed:
                    with (args.existing_processed / name).open("rb") as previous:
                        while chunk := previous.read(1024 * 1024):
                            dest.write(chunk)
                for part in parts:
                    with (part / name).open("rb") as source:
                        while chunk := source.read(1024 * 1024):
                            dest.write(chunk)
    summary = {
        "dataset_revision": "a5ec6ad8428715a689ee62cf7cef82334773c958",
        "model": identity,
        "chat_template": "Qwen3 native, enable_thinking=False",
        "context_tokens": CONTEXT,
        "kv_block_tokens": BLOCK,
        "tensor_parallel_size": 1,
        "sampled_independent_trajectories": len(selected),
        "reused_existing_reconstructed_trajectories": prefix_count,
        "source_manifest_sha256": hashlib.sha256((args.source / "sample_manifest.json").read_bytes()).hexdigest(),
    }
    (args.output / "identity.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Qwen3 reconstruction completed", flush=True)


if __name__ == "__main__":
    main()
