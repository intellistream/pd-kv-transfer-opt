"""Recompute the C.3 results from the frozen client and two guarded archives."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if (root / "B3/process.exit").read_text().strip() != "0":
        raise RuntimeError("Formal replay did not finish successfully")
    for label in ("112", "180"):
        target = root / "nodes" / label
        target.mkdir(parents=True, exist_ok=True)
        if not (target / "shutdown.json").is_file():
            subprocess.run(["tar", "-xzf", str(root / f"node-{label}.tar.gz"),
                            "-C", str(target)], check=True)
        receipt = json.loads((target / "shutdown.json").read_text())
        assert all(receipt[key] for key in ("services_exited", "sampler_exited", "devices_released"))
    for name in ("analyze.py", "analyze_turnover.py", "analyze_h2d.py", "compare_b3.py", "plot.py"):
        with (root / f"{Path(name).stem}.log").open("w") as log:
            subprocess.run([sys.executable, str(root / "code" / name), str(root)],
                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.executable, "code/publish.py", ".", "public-evidence"],
                   cwd=root, check=True)
    from publish import copy_task_table, digest

    for name in ("h2d_inclusive.json", "c3_comparison.json", "h2d_job_stages.csv"):
        src, dst = root / "analysis" / name, root / "public-evidence/analysis" / name
        if name.endswith(".csv"):
            copy_task_table(src, dst)
        else:
            shutil.copyfile(src, dst)
    public = root / "public-evidence"
    files = [path for path in sorted(public.rglob("*"))
             if path.is_file() and path.name != "SHA256SUMS"]
    (public / "SHA256SUMS").write_text(
        "".join(f"{digest(path)}  {path.relative_to(public).as_posix()}\n" for path in files)
    )


if __name__ == "__main__":
    main()
