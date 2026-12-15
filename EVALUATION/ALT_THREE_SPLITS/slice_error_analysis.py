"""
Fine-Grained Subgroup & Slice Diagnostics for CrossVQA (ALT_THREE_SPLITS).

Joins `preds_{eval_split}_{docvqa,textvqa}.jsonl` with
`DATA_PIPELINE/ALT_THREE_SPLITS/splits/crossvqa_split_manifest_pooled.parquet`
and evaluates Z0, B1–B5 (+ M1–M3) across:
  1. Question Prefix (`what`, `how many/much`, `who`, `where`, `when`, `boolean`, `other`)
  2. Ground-Truth Answer Type (`numeric`, `boolean`, `short_1_2_words`, `long_3plus_words`)
  3. OCR Token Density (`zero_ocr`, `sparse_1_15`, `medium_16_100`, `dense_gt100`)
  4. TextVQA Annotator Consensus (`high_8_10`, `medium_5_7`, `low_le_4`)

Outputs:
  - EVALUATION/ALT_THREE_SPLITS/results/{eval_split}/slice_diagnostics.json
  - EVALUATION/ALT_THREE_SPLITS/results/{eval_split}/slice_diagnostics.md
  - EVALUATION/ALT_THREE_SPLITS/figures/{eval_split}/fig_subgroup_breakdown.png
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = _EVAL_DIR.parents[1]
for _p in (str(REPO_ROOT), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _eval_common import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    load_manifest_lookup,
    normalize_answer,
    parse_exp_aliases,
    resolve_run_with_fallback,
)

DEFAULT_EXPS = ["Z0", "B1", "B2", "B3", "B3_2ep", "B4", "B5", "B6", "B6_soft", "M1", "M1_hard", "M2", "M3"]

QUESTION_PREFIXES = ("what", "how_many_much", "who", "where", "when", "boolean", "other")
ANSWER_TYPES = ("numeric", "boolean", "short_1_2_words", "long_3plus_words")
OCR_DENSITIES = ("zero_ocr", "sparse_1_15", "medium_16_100", "dense_gt100")
CONSENSUS_LEVELS = ("high_8_10", "medium_5_7", "low_le_4")


def classify_question_prefix(question: str) -> str:
    q = question.strip().lower()
    if q.startswith(("how many", "how much")):
        return "how_many_much"
    if q.startswith("what"):
        return "what"
    if q.startswith("who"):
        return "who"
    if q.startswith("where"):
        return "where"
    if q.startswith("when"):
        return "when"
    if q.startswith(("is ", "are ", "was ", "were ", "do ", "does ", "did ", "can ", "could ", "has ", "have ", "will ")):
        return "boolean"
    return "other"


def classify_answer_type(answers: Sequence[str]) -> str:
    cleaned = [normalize_answer(str(a)) for a in (answers or []) if str(a).strip()]
    if not cleaned:
        return "short_1_2_words"
    rep = Counter(cleaned).most_common(1)[0][0]
    if rep in ("yes", "no"):
        return "boolean"
    if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?%?", rep.replace(" ", "")):
        return "numeric"
    n_words = len(rep.split())
    return "short_1_2_words" if n_words <= 2 else "long_3plus_words"


def classify_ocr_density(ocr_count: int) -> str:
    if ocr_count <= 0:
        return "zero_ocr"
    if ocr_count <= 15:
        return "sparse_1_15"
    if ocr_count <= 100:
        return "medium_16_100"
    return "dense_gt100"


def classify_consensus(answers: Sequence[str]) -> str:
    if not answers:
        return "low_le_4"
    normed = [normalize_answer(str(a)) for a in answers]
    top_cnt = Counter(normed).most_common(1)[0][1]
    if top_cnt >= 8:
        return "high_8_10"
    if top_cnt >= 5:
        return "medium_5_7"
    return "low_le_4"


def evaluate_domain_slices(
    jsonl_path: Path,
    domain: str,
    manifest_lookup: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    score_key = "anls" if domain == "docvqa" else "vqa_accuracy"
    buckets: Dict[str, Dict[str, List[float]]] = {
        "question_prefix": defaultdict(list),
        "answer_type": defaultdict(list),
        "ocr_density": defaultdict(list),
    }
    if domain == "textvqa":
        buckets["annotator_consensus"] = defaultdict(list)

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = str(rec.get("sample_id", ""))
            score = float(rec.get(score_key, 0.0))
            q = str(rec.get("question", ""))
            ans = rec.get("answers") or []
            meta = manifest_lookup.get(sid)
            ocr_cnt = int(meta["ocr_token_count"]) if meta is not None else -1

            buckets["question_prefix"][classify_question_prefix(q)].append(score)
            buckets["answer_type"][classify_answer_type(ans)].append(score)
            if ocr_cnt >= 0:
                buckets["ocr_density"][classify_ocr_density(ocr_cnt)].append(score)
            if domain == "textvqa":
                buckets["annotator_consensus"][classify_consensus(ans)].append(score)

    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for axis, mapping in buckets.items():
        out[axis] = {}
        for slice_name, vals in mapping.items():
            arr = np.asarray(vals, dtype=np.float64)
            out[axis][slice_name] = {
                "n": int(len(arr)),
                "mean": round(float(arr.mean()), 6) if len(arr) else 0.0,
            }
    return out


def render_slice_markdown(report: Dict[str, Any]) -> str:
    exps = list(report["runs"].keys())
    lines = [
        f"# CrossVQA Fine-Grained Slice Diagnostics (`{report['eval_split']}`, `{report['model']}`)",
        "",
    ]
    for domain, label, metric_name in (
        ("docvqa", "DocVQA", "ANLS"),
        ("textvqa", "TextVQA", "VQA-Acc"),
    ):
        lines.append(f"## {label} ({metric_name})")
        lines.append("")
        axes = [
            ("answer_type", "Answer Type", ANSWER_TYPES),
            ("question_prefix", "Question Prefix", QUESTION_PREFIXES),
            ("ocr_density", "OCR Token Density", OCR_DENSITIES),
        ]
        if domain == "textvqa":
            axes.append(("annotator_consensus", "Annotator Consensus", CONSENSUS_LEVELS))

        for axis_key, axis_title, order in axes:
            lines.append(f"### {axis_title}")
            lines.append("")
            hdr = "| Slice | N | " + " | ".join(exps) + " |"
            sep = "| :--- | ---: | " + " | ".join(["---:"] * len(exps)) + " |"
            lines.extend([hdr, sep])
            for sl in order:
                # Find sample count from first run having this slice
                n_val = 0
                for e in exps:
                    st = report["runs"][e].get(domain, {}).get(axis_key, {}).get(sl)
                    if st:
                        n_val = st["n"]
                        break
                if n_val == 0:
                    continue
                vals = []
                for e in exps:
                    st = report["runs"][e].get(domain, {}).get(axis_key, {}).get(sl)
                    vals.append(f"{100.0 * st['mean']:.2f}" if st else "—")
                lines.append(f"| `{sl}` | {n_val:,} | " + " | ".join(vals) + " |")
            lines.append("")
    return "\n".join(lines)


def plot_subgroup_breakdown(report: Dict[str, Any], out_path: Path) -> None:
    runs = report["runs"]
    focus_exps = [e for e in ("Z0", "B1", "B2", "B3", "B3_2ep", "B4", "B5", "B6", "M1", "M2", "M3") if e in runs]
    if not focus_exps:
        return

    colors = {
        "Z0": "#7f7f7f",
        "B1": "#0072B2",
        "B2": "#E69F00",
        "B3": "#CC79A7",
        "B3_2ep": "#AA4499",
        "B4": "#009E73",
        "B5": "#D55E00",
        "B6": "#332288",
        "M1": "#117733",
        "M2": "#F0E442",
        "M3": "#000000",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    panels = [
        (axes[0], "docvqa", "answer_type", ANSWER_TYPES, "DocVQA ANLS (%) by Answer Type"),
        (axes[1], "textvqa", "ocr_density", OCR_DENSITIES, "TextVQA VQA-Acc (%) by OCR Density"),
    ]

    for ax, dom, axis_key, cat_order, title in panels:
        cats = [
            c for c in cat_order
            if any(runs[e].get(dom, {}).get(axis_key, {}).get(c, {}).get("n", 0) > 0 for e in focus_exps)
        ]
        if not cats:
            ax.set_visible(False)
            continue
        x = np.arange(len(cats))
        width = min(0.82 / max(len(focus_exps), 1), 0.16)
        offsets = (np.arange(len(focus_exps)) - (len(focus_exps) - 1) / 2.0) * width

        for idx, e in enumerate(focus_exps):
            ys = [
                100.0 * runs[e].get(dom, {}).get(axis_key, {}).get(c, {}).get("mean", 0.0)
                for c in cats
            ]
            ax.bar(x + offsets[idx], ys, width=width * 0.92, label=e, color=colors.get(e, "#444444"))

        n_labels = []
        for c in cats:
            n_val = next(
                (runs[e].get(dom, {}).get(axis_key, {}).get(c, {}).get("n", 0) for e in focus_exps if runs[e].get(dom, {}).get(axis_key, {}).get(c)),
                0,
            )
            n_labels.append(f"{c}\n(n={n_val:,})")

        ax.set_xticks(x)
        ax.set_xticklabels(n_labels, fontsize=9)
        ax.set_ylabel("Score (%)", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, 100)
        ax.legend(ncol=min(len(focus_exps), 4), fontsize=8.5, frameon=True)

    fig.suptitle(f"CrossVQA Subgroup Diagnostics ({report['model']}, split={report['eval_split']})", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-grained subgroup/slice evaluation.")
    parser.add_argument("--runs_root", default="TRAIN/ALT_THREE_SPLITS/runs")
    parser.add_argument("--model", default="smolvlm_500m")
    parser.add_argument("--namespace", default="ebs64_v2")
    parser.add_argument("--fallback_namespaces", nargs="*", default=["ebs64", "default"])
    parser.add_argument("--exp_alias", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_split", default="validation", choices=["validation", "test"])
    parser.add_argument("--exps", nargs="+", default=DEFAULT_EXPS)
    parser.add_argument("--manifest_path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--fig_dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"EVALUATION/ALT_THREE_SPLITS/results/{args.eval_split}")
    fig_dir = Path(args.fig_dir) if args.fig_dir else Path(f"EVALUATION/ALT_THREE_SPLITS/figures/{args.eval_split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    aliases = parse_exp_aliases(args.exp_alias)
    manifest_lookup = load_manifest_lookup(
        manifest_path=Path(args.manifest_path) if args.manifest_path else None,
        split_filter=args.eval_split,
    )

    runs_out: Dict[str, Any] = {}
    for exp in args.exps:
        res = resolve_run_with_fallback(
            runs_root=Path(args.runs_root),
            model=args.model,
            namespace=args.namespace,
            exp=exp,
            seed=args.seed,
            few_shot_pct=100,
            eval_split=args.eval_split,
            aliases=aliases,
            fallback_namespaces=args.fallback_namespaces,
        )
        run_dir: Optional[Path] = res["run_dir"]
        if run_dir is None:
            continue
        doc_p = run_dir / f"preds_{args.eval_split}_docvqa.jsonl"
        tv_p = run_dir / f"preds_{args.eval_split}_textvqa.jsonl"
        runs_out[exp] = {
            "source_namespace": res["source_namespace"],
            "docvqa": evaluate_domain_slices(doc_p, "docvqa", manifest_lookup),
            "textvqa": evaluate_domain_slices(tv_p, "textvqa", manifest_lookup),
        }

    report = {
        "model": args.model,
        "namespace": args.namespace,
        "seed": args.seed,
        "eval_split": args.eval_split,
        "manifest_loaded": bool(manifest_lookup),
        "runs": runs_out,
    }
    (out_dir / "slice_diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "slice_diagnostics.md").write_text(render_slice_markdown(report), encoding="utf-8")
    plot_subgroup_breakdown(report, fig_dir / "fig_subgroup_breakdown.png")
    print(f"[{args.eval_split}] Slice diagnostics computed for {list(runs_out.keys())} -> {out_dir}")


if __name__ == "__main__":
    main()
