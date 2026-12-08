"""
Optional CLI utility to populate DEMO/assets/examples/ with curated DocVQA & TextVQA
test samples from the canonical Hugging Face datasets (gamusa/*-canonical@three-splits).

Not executed by default; DEMO/assets/examples/ stays empty unless the user runs this script.

Usage:
    python DEMO/scripts/fetch_examples.py --per-domain 3
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from DEMO.core.settings import DemoSettings, ensure_safe_hf_env  # noqa: E402

ensure_safe_hf_env()


def fetch_examples(
    per_domain: int = 3,
    split: str = "test",
    output_dir: Path | None = None,
    sample_ids: List[str] | None = None,
) -> Path:
    from datasets import load_dataset
    from PIL import Image, ImageOps

    settings = DemoSettings.from_env(project_root=_PROJECT_ROOT)
    examples_dir = (output_dir or (_PROJECT_ROOT / "DEMO" / "assets" / "examples")).resolve()
    examples_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(sample_ids) if sample_ids else None

    repos = {
        "docvqa": "gamusa/docvqa-canonical",
        "textvqa": "gamusa/textvqa-canonical",
    }

    manifest_items: List[Dict[str, Any]] = []
    for domain, repo_id in repos.items():
        domain_dir = examples_dir / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        domain_wanted = {s for s in wanted if s.startswith(f"{domain}_")} if wanted else None
        if wanted is not None and not domain_wanted:
            continue

        ds = load_dataset(repo_id, revision="three-splits", split=split, streaming=True, token=settings.hf_token)
        count = 0
        for row in ds:
            sample_id = str(row.get("sample_id", f"{domain}_{count}"))
            if domain_wanted is not None and sample_id not in domain_wanted:
                continue
            if domain_wanted is None and count >= per_domain:
                break

            answers = [str(a) for a in (row.get("answers") or []) if str(a).strip()]
            if not answers and row.get("canonical_answer"):
                answers = [str(row["canonical_answer"])]
            if not answers:
                continue

            img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
            with Image.open(io.BytesIO(img_bytes)) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
            out_img = domain_dir / f"{sample_id}.png"
            img.save(out_img, format="PNG")

            try:
                rel_path = out_img.relative_to(_PROJECT_ROOT).as_posix()
            except ValueError:
                rel_path = str(out_img)

            manifest_items.append(
                {
                    "id": sample_id,
                    "domain": domain,
                    "image_path": rel_path,
                    "question": str(row.get("question", "")),
                    "answers": answers,
                    "note": f"Streamed from {repo_id}@three-splits ({split})",
                }
            )
            count += 1
            if domain_wanted is not None and count >= len(domain_wanted):
                break

    manifest_path = examples_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"examples": manifest_items}, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch optional curated examples into DEMO/assets/examples/.")
    parser.add_argument("--per-domain", type=int, default=3, help="Number of samples per domain (docvqa, textvqa).")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional target directory relative to repo root (defaults to DEMO/assets/examples).",
    )
    parser.add_argument(
        "--sample-ids",
        nargs="*",
        default=None,
        help="Optional specific sample_ids to extract (e.g. textvqa_680 docvqa_740).",
    )
    args = parser.parse_args()
    out_dir = (_PROJECT_ROOT / args.output_dir) if args.output_dir else None
    out = fetch_examples(
        per_domain=args.per_domain,
        split=args.split,
        output_dir=out_dir,
        sample_ids=args.sample_ids,
    )
    print(f"Wrote curated example manifest to {out.relative_to(_PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
