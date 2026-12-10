"""Adapt copies of the frozen C.2 analyzers to the C.3 run identifiers."""
import argparse
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected C.2 analysis anchor: {old!r}")
    return text.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2_code", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for name in ("analyze.py", "analyze_turnover.py", "plot.py", "publish.py"):
        text = (args.c2_code / name).read_text(encoding="utf-8")
        if name == "analyze.py":
            text = replace_once(text, "(?:b|c|c2)", "(?:b|c|c2|c3)")
        elif name == "analyze_turnover.py":
            text = replace_once(text, '(["exp2", "c"], ["exp2", "c2"])',
                                '(["exp2", "c"], ["exp2", "c2"], ["exp2", "c3"])')
        elif name == "publish.py":
            text = replace_once(text, "EVENT_FIELDS = {", 'EVENT_FIELDS = {\n'
                                '    "h2d_backend", "h2d_begin_ns", "h2d_pack_ms", '
                                '"h2d_api_ms", "h2d_scratch_wait_ms",')
            text = replace_once(text, "EVENT_NAMES = {",
                                'EVENT_NAMES = {\n    "h2d_dim_exchange_issued",')
            anchor = '"HBM_blocks_including_null": launch["hbm_blocks"],'
            text = replace_once(text, anchor, anchor + '\n'
                                '                "h2d_backend": launch.get("h2d_backend"),\n'
                                '                "h2d_scratch": launch.get("h2d_scratch"),')
        text = text.replace("EXP2-C.2", "EXP2-C.3")
        (args.destination / name).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
