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
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

from sample_error_taxonomy import ERROR_TAXONOMY_CLASSES  # noqa: E402

VALID_ERROR_CLASSES = tuple(ERROR_TAXONOMY_CLASSES.keys())


def compute_cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> Dict[str, Any]:
    """Computes inter-rater percent agreement and unweighted Cohen's kappa over E1..E7."""
    pairs = [(str(a).strip(), str(b).strip()) for a, b in zip(labels_a, labels_b) if str(a).strip() and str(b).strip()]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agree": 0, "agreement_pct": 0.0, "kappa": 0.0, "disagreements": []}

    agree = sum(1 for a, b in pairs if a == b)
    po = agree / n
    cnt_a = Counter(a for a, _ in pairs)
    cnt_b = Counter(b for _, b in pairs)
    cats = sorted(set(cnt_a.keys()) | set(cnt_b.keys()))
    pe = sum((cnt_a[c] / n) * (cnt_b[c] / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if agree == n else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "agree": agree,
        "agreement_pct": round(100.0 * po, 2),
        "kappa": round(float(kappa), 4),
    }


def merge_partner_csvs(
    partner_csvs: Sequence[Path],
    merged_out: Path,
    base_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Merges partner-annotated error taxonomy CSVs (supporting shared inter-rater overlap items),
    computes Cohen's kappa on double-annotated samples, and writes a consolidated CSV + kappa report.
    """
    if len(partner_csvs) < 2:
        raise ValueError("Expected at least two partner CSV paths for --merge_partner_csvs.")

    def _read_rows(p: Path) -> Dict[str, Dict[str, str]]:
        out: Dict[str, Dict[str, str]] = {}
        with p.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                tid = (r.get("taxonomy_id") or r.get("sample_id") or "").strip()
                if tid:
                    out[tid] = r
        return out

    p1_map = _read_rows(partner_csvs[0])
    p2_map = _read_rows(partner_csvs[1])

    order_keys: List[str] = []
    base_rows: Dict[str, Dict[str, str]] = {}
    if base_csv and base_csv.exists():
        with base_csv.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                tid = (r.get("taxonomy_id") or r.get("sample_id") or "").strip()
                if tid:
                    order_keys.append(tid)
                    base_rows[tid] = dict(r)
    for m in (p1_map, p2_map):
        for tid, r in m.items():
            if tid not in base_rows:
                order_keys.append(tid)
                base_rows[tid] = dict(r)

    overlap_a, overlap_b, disagreements = [], [], []
    merged_rows: List[Dict[str, str]] = []
    for tid in order_keys:
        row = dict(base_rows[tid])
        r1 = p1_map.get(tid, {})
        r2 = p2_map.get(tid, {})
        c1 = (r1.get("error_class_E1_to_E7") or "").strip().upper()
        c2 = (r2.get("error_class_E1_to_E7") or "").strip().upper()
        if c1 and c1 not in VALID_ERROR_CLASSES:
            raise ValueError(f"Invalid error class '{c1}' for {tid} in {partner_csvs[0]}")
        if c2 and c2 not in VALID_ERROR_CLASSES:
            raise ValueError(f"Invalid error class '{c2}' for {tid} in {partner_csvs[1]}")

        if c1 and c2:
            overlap_a.append(c1)
            overlap_b.append(c2)
            if c1 != c2:
                disagreements.append({
                    "taxonomy_id": tid,
                    "domain": row.get("domain", ""),
                    "question": row.get("question", ""),
                    "prediction": row.get("prediction", ""),
                    "ground_truths": row.get("ground_truths", ""),
                    "partner_1_class": c1,
                    "partner_1_notes": (r1.get("notes") or "").strip(),
                    "partner_2_class": c2,
                    "partner_2_notes": (r2.get("notes") or "").strip(),
                    "adjudicated_class": c1,
                })

        final_cls = c1 or c2 or (row.get("error_class_E1_to_E7") or "").strip().upper()
        notes_parts = []
        for tag, src in (("P1", r1), ("P2", r2)):
            n_txt = (src.get("notes") or "").strip()
            if n_txt:
                notes_parts.append(f"[{tag}] {n_txt}")
        if not notes_parts and (row.get("notes") or "").strip():
            notes_parts.append((row.get("notes") or "").strip())
        if c1 and c2:
            agree_tag = "agree" if c1 == c2 else f"CONFLICT(P1={c1},P2={c2})"
            notes_parts.append(f"[IRR:{agree_tag}]")

        row["error_class_E1_to_E7"] = final_cls
        row["notes"] = " | ".join(notes_parts)
        if r1.get("annotator_id") or r2.get("annotator_id"):
            who = "+".join(x for x in [(r1.get("annotator_id") or "").strip(), (r2.get("annotator_id") or "").strip()] if x)
            row["annotator_id"] = who
        merged_rows.append(row)

    kappa_stats = compute_cohens_kappa(overlap_a, overlap_b)
    fieldnames = list(merged_rows[0].keys()) if merged_rows else []
    for extra in ("annotator_id",):
        if any(extra in r for r in merged_rows) and extra not in fieldnames:
            fieldnames.append(extra)
    merged_out.parent.mkdir(parents=True, exist_ok=True)
    with merged_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in merged_rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    kappa_md = merged_out.parent / f"{merged_out.stem}_kappa_report.md"
    lines = [
        f"# Inter-Rater Reliability Report ({merged_out.name})",
        "",
        f"- Partner 1 CSV: `{partner_csvs[0]}` ({sum(1 for r in p1_map.values() if (r.get('error_class_E1_to_E7') or '').strip())} labeled)",
        f"- Partner 2 CSV: `{partner_csvs[1]}` ({sum(1 for r in p2_map.values() if (r.get('error_class_E1_to_E7') or '').strip())} labeled)",
        f"- Overlap items double-annotated: **{kappa_stats['n']}**",
        f"- Raw agreement: **{kappa_stats['agree']}/{kappa_stats['n']} ({kappa_stats['agreement_pct']:.2f}%)**",
        f"- Cohen's kappa ($\\kappa$): **{kappa_stats['kappa']:.4f}**",
        f"- Disagreements needing joint adjudication: **{len(disagreements)}**",
        "",
    ]
    if disagreements:
        lines.extend([
            "| ID | Domain | Partner 1 | Partner 2 | Question | Prediction |",
            "| :--- | :---: | :---: | :---: | :--- | :--- |",
        ])
        for d in disagreements:
            lines.append(
                f"| {d['taxonomy_id']} | {d['domain']} | {d['partner_1_class']} | {d['partner_2_class']} | "
                f"{d['question'][:50]} | {d['prediction'][:40]} |"
            )
    kappa_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"merged_rows": len(merged_rows), "kappa": kappa_stats, "disagreements": disagreements, "kappa_report": str(kappa_md)}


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

    labels = [
        textwrap.fill(
            f"{k}: {ERROR_TAXONOMY_CLASSES.get(k, 'Pending visual inspection')}",
            width=36,
            subsequent_indent="    ",
        )
        for k in cats
    ]
    doc_cnts = [doc_c.get(k, 0) for k in cats]
    tv_cnts = [tv_c.get(k, 0) for k in cats]
    doc_pct = [100.0 * c / doc_tot for c in doc_cnts]
    tv_pct = [100.0 * c / tv_tot for c in tv_cnts]

    y = np.arange(len(cats))
    h = 0.36
    fig, ax = plt.subplots(figsize=(10.8, 5.6), dpi=300)
    bars_doc = ax.barh(y - h / 2, doc_pct, height=h, label=f"DocVQA (n={summary['doc_total']})", color="#0072B2")
    bars_tv = ax.barh(y + h / 2, tv_pct, height=h, label=f"TextVQA (n={summary['tv_total']})", color="#E69F00")

    for bar, cnt, pct in zip(bars_doc, doc_cnts, doc_pct):
        if cnt > 0:
            ax.text(pct + 0.8, bar.get_y() + bar.get_height() / 2, f"{cnt} ({pct:.0f}%)", va="center", ha="left", fontsize=8.5, color="#004C77")
    for bar, cnt, pct in zip(bars_tv, tv_cnts, tv_pct):
        if cnt > 0:
            ax.text(pct + 0.8, bar.get_y() + bar.get_height() / 2, f"{cnt} ({pct:.0f}%)", va="center", ha="left", fontsize=8.5, color="#996300")

    max_pct = max(max(doc_pct, default=0.0), max(tv_pct, default=0.0), 10.0)
    ax.set_xlim(0, max_pct * 1.16)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Share of Sampled Failures (%)", fontsize=10)
    ax.set_title(f"Error Taxonomy Distribution ({exp_tag} — {mode_note})", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=9.5, frameon=True, loc="lower right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize E1–E7 error taxonomy CSV into table and figure.")
    parser.add_argument("--csv", required=False, default=None, help="Path to error_taxonomy_*.csv")
    parser.add_argument("--merge_partner_csvs", nargs=2, default=None, help="Two partner CSV paths to merge with Cohen's kappa calculation.")
    parser.add_argument("--base_csv", default=None, help="Optional canonical base worksheet CSV to preserve sample ordering during merge.")
    parser.add_argument("--merged_out", default=None, help="Output path for merged CSV (defaults to --base_csv or EVALUATION/.../error_taxonomy_200_B4.csv).")
    parser.add_argument("--use_suggested_preview", action="store_true", help="Fallback to suggested_class_E1_to_E7 when manual column is blank.")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--fig_dir", default=None)
    args = parser.parse_args()

    if args.merge_partner_csvs:
        p1, p2 = Path(args.merge_partner_csvs[0]), Path(args.merge_partner_csvs[1])
        base_p = Path(args.base_csv) if args.base_csv else (Path(args.csv) if args.csv else None)
        merged_p = Path(args.merged_out) if args.merged_out else (base_p or p1.parent / "merged_error_taxonomy.csv")
        irr = merge_partner_csvs([p1, p2], merged_out=merged_p, base_csv=base_p)
        print(
            f"Merged {irr['merged_rows']} rows -> {merged_p} | "
            f"Overlap n={irr['kappa']['n']}, agree={irr['kappa']['agreement_pct']}%, "
            f"Cohen's kappa={irr['kappa']['kappa']:.4f} | Report: {irr['kappa_report']}"
        )
        csv_path = merged_p
    elif args.csv:
        csv_path = Path(args.csv)
    else:
        raise ValueError("Provide --csv or --merge_partner_csvs.")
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
