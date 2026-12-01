"""
Aggregates an annotated (or pre-tagged) E1–E7 error taxonomy CSV into:
  - Markdown summary table (`error_taxonomy_summary_{exp}.md`)
  - LaTeX thesis table (`error_taxonomy_summary_{exp}.tex`)
  - 300-dpi grouped horizontal bar chart (`fig_error_taxonomy_{exp}.png`)

Usage:
    python EVALUATION/ALT_THREE_SPLITS/summarize_error_taxonomy.py \
        --csv EVALUATION/ALT_THREE_SPLITS/results/validation/error_taxonomy_200_B4.csv \
        --use_suggested_preview
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from sample_error_taxonomy import ERROR_TAXONOMY_CLASSES  # noqa: E402


def summarize_csv(csv_path: Path, use_suggested_preview: bool = False) -> Dict[str, object]:
    with csv_path.open("r", encoding="utf-8") as f:
        rows: List[Dict[str, str]] = list(csv.DictReader(f))

    doc_counts: Counter[str] = Counter()
    tv_counts: Counter[str] = Counter()
    confirmed_n = 0
    preview_n = 0
    unlabeled_n = 0

    for r in rows:
        cls = (r.get("error_class_E1_to_E7") or "").strip()
        if cls:
            confirmed_n += 1
        elif use_suggested_preview:
            cls = (r.get("suggested_class_E1_to_E7") or "").strip()
            if cls:
                preview_n += 1
            else:
                cls = "Unassigned"
                unlabeled_n += 1
        else:
            cls = "Unlabeled"
            unlabeled_n += 1

        if r.get("domain") == "docvqa":
            doc_counts[cls] += 1
        else:
            tv_counts[cls] += 1

    return {
        "total": len(rows),
        "confirmed_n": confirmed_n,
        "preview_n": preview_n,
        "unlabeled_n": unlabeled_n,
        "doc_total": sum(doc_counts.values()),
        "tv_total": sum(tv_counts.values()),
        "doc_counts": doc_counts,
        "tv_counts": tv_counts,
    }


def render_markdown(summary: Dict[str, object], exp_tag: str, mode_note: str) -> str:
    doc_tot = max(int(summary["doc_total"]), 1)
    tv_tot = max(int(summary["tv_total"]), 1)
    tot = max(int(summary["total"]), 1)
    doc_c: Counter[str] = summary["doc_counts"]  # type: ignore[assignment]
    tv_c: Counter[str] = summary["tv_counts"]  # type: ignore[assignment]

    lines = [
        f"# Error Taxonomy Summary (`{exp_tag}` — {mode_note})",
        "",
        f"- Total sampled failures: **{summary['total']}** (DocVQA: **{summary['doc_total']}**, TextVQA: **{summary['tv_total']}**)",
        f"- Confirmed labels: **{summary['confirmed_n']}** | Auto-suggested preview: **{summary['preview_n']}** | Unassigned/Visual-review pending: **{summary['unlabeled_n']}**",
        "",
        "| Class | Error Category | DocVQA Count (%) | TextVQA Count (%) | Total Count (%) |",
        "| :---: | :--- | ---: | ---: | ---: |",
    ]

    all_keys = list(ERROR_TAXONOMY_CLASSES.keys()) + ["Unassigned", "Unlabeled"]
    for k in all_keys:
        dc = doc_c.get(k, 0)
        tc = tv_c.get(k, 0)
        if k in ("Unassigned", "Unlabeled") and (dc + tc) == 0:
            continue
        desc = ERROR_TAXONOMY_CLASSES.get(k, "Pending visual inspection (`E1`/`E2`/`E3`)")
        lines.append(
            f"| **{k}** | {desc} | {dc} ({100.0 * dc / doc_tot:.1f}%) | "
            f"{tc} ({100.0 * tc / tv_tot:.1f}%) | {dc + tc} ({100.0 * (dc + tc) / tot:.1f}%) |"
        )
    return "\n".join(lines) + "\n"


def render_latex(summary: Dict[str, object], exp_tag: str) -> str:
    doc_tot = max(int(summary["doc_total"]), 1)
    tv_tot = max(int(summary["tv_total"]), 1)
    doc_c: Counter[str] = summary["doc_counts"]  # type: ignore[assignment]
    tv_c: Counter[str] = summary["tv_counts"]  # type: ignore[assignment]

    lines = [
        "\\begin{tabular}{llcc}",
        "\\toprule",
        "Code & Error Class & DocVQA (\\%) & TextVQA (\\%) \\\\",
        "\\midrule",
    ]
    for k, desc in ERROR_TAXONOMY_CLASSES.items():
        dc = doc_c.get(k, 0)
        tc = tv_c.get(k, 0)
        lines.append(f"{k} & {desc} & {dc} ({100.0 * dc / doc_tot:.1f}\\%) & {tc} ({100.0 * tc / tv_tot:.1f}\\%) \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def plot_summary(summary: Dict[str, object], out_path: Path, exp_tag: str, mode_note: str) -> None:
    doc_tot = max(int(summary["doc_total"]), 1)
    tv_tot = max(int(summary["tv_total"]), 1)
    doc_c: Counter[str] = summary["doc_counts"]  # type: ignore[assignment]
    tv_c: Counter[str] = summary["tv_counts"]  # type: ignore[assignment]

    cats = list(ERROR_TAXONOMY_CLASSES.keys())
    if doc_c.get("Unassigned", 0) + tv_c.get("Unassigned", 0) > 0:
        cats.append("Unassigned")
    if doc_c.get("Unlabeled", 0) + tv_c.get("Unlabeled", 0) > 0:
        cats.append("Unlabeled")

    labels = [f"{k}: {ERROR_TAXONOMY_CLASSES.get(k, 'Pending visual inspection')[:38]}" for k in cats]
    doc_pct = [100.0 * doc_c.get(k, 0) / doc_tot for k in cats]
    tv_pct = [100.0 * tv_c.get(k, 0) / tv_tot for k in cats]

    y = np.arange(len(cats))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    ax.barh(y - h / 2, doc_pct, height=h, label=f"DocVQA (n={summary['doc_total']})", color="#0072B2")
    ax.barh(y + h / 2, tv_pct, height=h, label=f"TextVQA (n={summary['tv_total']})", color="#E69F00")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Share of Sampled Failures (%)", fontsize=10)
    ax.set_title(f"Error Taxonomy Distribution ({exp_tag} — {mode_note})", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=9.5, frameon=True)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize E1–E7 error taxonomy CSV into table and figure.")
    parser.add_argument("--csv", required=True, help="Path to error_taxonomy_*.csv")
    parser.add_argument("--use_suggested_preview", action="store_true", help="Fallback to suggested_class_E1_to_E7 when manual column is blank.")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--fig_dir", default=None)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    m = re.search(r"error_taxonomy_[^_]+_(.+?)\.csv$", csv_path.name)
    exp_tag = m.group(1) if m else csv_path.stem

    out_dir = Path(args.out_dir) if args.out_dir else csv_path.parent
    split_name = csv_path.parent.name if csv_path.parent.name in ("validation", "test") else "validation"
    fig_dir = Path(args.fig_dir) if args.fig_dir else Path(f"EVALUATION/ALT_THREE_SPLITS/figures/{split_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = summarize_csv(csv_path, use_suggested_preview=args.use_suggested_preview)
    mode_note = "Rule-Based Pre-Tag Preview" if (args.use_suggested_preview and summary["confirmed_n"] == 0) else "Annotated"

    (out_dir / f"error_taxonomy_summary_{exp_tag}.md").write_text(render_markdown(summary, exp_tag, mode_note), encoding="utf-8")
    (out_dir / f"error_taxonomy_summary_{exp_tag}.tex").write_text(render_latex(summary, exp_tag), encoding="utf-8")
    plot_summary(summary, fig_dir / f"fig_error_taxonomy_{exp_tag}.png", exp_tag, mode_note)
    print(f"Summarized {csv_path} -> {out_dir / f'error_taxonomy_summary_{exp_tag}.md'} & {fig_dir / f'fig_error_taxonomy_{exp_tag}.png'}")


if __name__ == "__main__":
    main()
