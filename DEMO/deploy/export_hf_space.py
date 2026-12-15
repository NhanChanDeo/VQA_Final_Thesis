"""
Bundles DEMO/ into a self-contained Hugging Face Spaces directory.
Note: Model weights are NOT bundled (downloaded lazily at runtime via HF Hub).

Usage:
    python DEMO/deploy/export_hf_space.py
    python DEMO/deploy/export_hf_space.py --output DEMO/.cache/hf_space_bundle --no-benchmarks
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
_DEMO_DIR = _PROJECT_ROOT / "DEMO"

SPACE_README_TEMPLATE = """---
title: CrossVQA Interactive Demo
emoji: "🔍"
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "6.33.0"
python_version: "3.12"
app_file: app.py
pinned: false
---

# CrossVQA: Cross-Domain Knowledge Transfer Demo

Interactive demonstration of **CrossVQA** (`HuggingFaceTB/SmolVLM-500M-Base` + PEFT LoRA & Dual-LoRA adapters `Z0`, `B1–B6`, `B3_2ep`, `M1`, and Few-Shot `B1`/`B4` at `1%–25%`) served from `gamusa/crossvqa-checkpoints`.

- Set `HF_TOKEN` under **Space Settings -> Variables and secrets** while `gamusa/crossvqa-checkpoints` is private.
- Once the checkpoint repository is public, the Space operates with or without `HF_TOKEN` (showing a warning banner if no token is configured).
"""


def export_space_bundle(output_dir: Path, include_benchmarks: bool = True) -> Path:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Core runtime files & packages from DEMO/
    for filename in ("__init__.py", "app.py", "serve_api.py", "requirements.txt"):
        shutil.copy2(_DEMO_DIR / filename, output_dir / filename)

    for folder in ("configs", "core", "ui", "api", "assets"):
        src = _DEMO_DIR / folder
        if src.exists():
            shutil.copytree(
                src,
                output_dir / folder,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
            )

    # Bundle standalone Dual-LoRA adapter runtime without pulling training-only polars deps
    adapters_src = _PROJECT_ROOT / "TRAIN" / "src" / "adapters.py"
    if adapters_src.is_file():
        train_dst = output_dir / "TRAIN" / "src"
        train_dst.mkdir(parents=True, exist_ok=True)
        (output_dir / "TRAIN" / "__init__.py").write_text("", encoding="utf-8")
        (train_dst / "__init__.py").write_text("", encoding="utf-8")
        shutil.copy2(adapters_src, train_dst / "adapters.py")

    # 2. Optional static verified benchmark tables & held-out test figures
    if include_benchmarks:
        results_json = _PROJECT_ROOT / "CROSSVQA_RESULTS_TO_DATE.json"
        if results_json.is_file():
            shutil.copy2(results_json, output_dir / "CROSSVQA_RESULTS_TO_DATE.json")
        figs_src = _PROJECT_ROOT / "EVALUATION" / "ALT_THREE_SPLITS" / "figures" / "test"
        if figs_src.is_dir():
            figs_dst = output_dir / "EVALUATION" / "ALT_THREE_SPLITS" / "figures" / "test"
            figs_dst.mkdir(parents=True, exist_ok=True)
            for png in figs_src.glob("*.png"):
                shutil.copy2(png, figs_dst / png.name)

    # 3. Generate HF Spaces README.md & .gitignore
    (output_dir / "README.md").write_text(SPACE_README_TEMPLATE, encoding="utf-8")
    (output_dir / ".gitignore").write_text(".cache/\n__pycache__/\n*.pyc\n.env\n", encoding="utf-8")
    return output_dir


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export standalone Hugging Face Spaces bundle for CrossVQA DEMO.")
    parser.add_argument(
        "--output",
        default="DEMO/.cache/hf_space_bundle",
        help="Relative output directory for the standalone Space bundle.",
    )
    parser.add_argument(
        "--no-benchmarks",
        action="store_true",
        help="Exclude CROSSVQA_RESULTS_TO_DATE.json and test figures from the Space bundle.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out = Path(args.output)
    if not out.is_absolute():
        out = _PROJECT_ROOT / out
    bundle = export_space_bundle(out, include_benchmarks=not args.no_benchmarks)
    try:
        disp = bundle.relative_to(_PROJECT_ROOT)
    except ValueError:
        disp = bundle
    print(f"Exported standalone HF Space bundle to: {disp}")


if __name__ == "__main__":
    main()
