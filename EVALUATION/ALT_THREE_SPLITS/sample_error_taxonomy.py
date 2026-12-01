"""
Deterministic Stratified Error Sampler & Rule-Based Pre-Tagger for Phase D 7-Class Failure Taxonomy (E1–E7).

Exports configurable failure counts per domain (including uncapped via `all` / `0` / `-1`),
stratified between zero-score (hard fail) and partial-score (near-miss) predictions,
enriched with manifest metadata (`ocr_token_count`, `group_key`) and deterministic
pre-tagging hints (`suggested_class_E1_to_E7`, `pretag_reason`) while leaving
`error_class_E1_to_E7` blank for human verification.

Usage:
    python EVALUATION/ALT_THREE_SPLITS/sample_error_taxonomy.py \
        --eval_split validation --namespace ebs64_v2 --exps B4 B1 B2 B5

    # Custom / uncapped per-domain counts:
    python EVALUATION/ALT_THREE_SPLITS/sample_error_taxonomy.py \
        --eval_split test --exps B4 --n_docvqa all --n_textvqa 150
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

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

ERROR_TAXONOMY_CLASSES = {
    "E1": "Optical / Recognition blurring artifacts",
    "E2": "Scene-object context reasoning confusion",
    "E3": "Spatial layout / tabular grid traversal errors",
    "E4": "Formatting / casing / lexical normalization mismatch",
    "E5": "Upstream OCR ceiling omissions",
    "E6": "Ground-truth ambiguity / conflicting annotations",
    "E7": "Token truncation / spatial downsampling limit",
}

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}


def _strip_lex_units(text: str) -> str:
    s = normalize_answer(text)
    s = re.sub(r"[$€£¥%,.:;]", "", s)
    parts = [_NUMBER_WORDS.get(w, w) for w in s.split()]
    return " ".join(parts).strip()


def parse_sample_limit(raw: Optional[str], fallback: int) -> Optional[int]:
    """Parses sample count where None uses fallback and <=0 or 'all'/'uncapped' means uncapped (None)."""
    if raw is None:
        return None if fallback <= 0 else int(fallback)
    val = str(raw).strip().lower()
    if val in ("all", "uncapped", "inf", "none", "-1", "0"):
        return None
    n = int(val)
    return None if n <= 0 else n


def suggest_error_class(
    domain: str,
    prediction: str,
    answers: List[str],
    anls: float,
    vqa_accuracy: float,
    ocr_token_count: int,
) -> Tuple[str, str, int]:
    """
    Deterministic rule-based pre-tagger returning (suggested_class, reason, annotator_max_agree).
    Never populates `error_class_E1_to_E7` directly.
    """
    norm_answers = [normalize_answer(str(a)) for a in (answers or [])]
    norm_pred = normalize_answer(str(prediction))
    cnt = Counter(norm_answers) if norm_answers else Counter()
    max_agree = cnt.most_common(1)[0][1] if cnt else 0
    pred_agree = cnt.get(norm_pred, 0)
    pred_words = len(str(prediction).split())

    # E7: Generation length near max_new_tokens=32 ceiling
    if pred_words >= 24 or len(str(prediction)) >= 130:
        return "E7", f"near_token_ceiling(words={pred_words},chars={len(str(prediction))})", max_agree

    # E4: Formatting / lexical / unit normalization mismatch
    lex_pred = _strip_lex_units(prediction)
    lex_gts = {_strip_lex_units(a) for a in (answers or [])}
    if (lex_pred and lex_pred in lex_gts) or (domain == "textvqa" and anls >= 0.5 and vqa_accuracy == 0.0):
        return "E4", f"lexical_or_anls_near_exact(anls={anls:.3f},vqa={vqa_accuracy:.3f})", max_agree

    # E6: Conflicting annotations / low consensus / minority-match
    if domain == "textvqa" and norm_answers:
        if any("unanswerable" in a for a in norm_answers):
            return "E6", "unanswerable_gt_present", max_agree
        if 1 <= pred_agree < 3 and vqa_accuracy < 1.0:
            return "E6", f"matches_minority_annotator({pred_agree}/{len(norm_answers)})", max_agree
        if max_agree <= 3:
            return "E6", f"low_annotator_consensus(max={max_agree}/{len(norm_answers)})", max_agree

    # E5: Zero upstream OCR tokens
    if ocr_token_count == 0:
        return "E5", "zero_ocr_tokens_on_image", max_agree

    # E1: Partial optical similarity (character typo / blur artifact)
    if (domain == "docvqa" and 0.25 <= anls < 0.5) or (domain == "textvqa" and 0.40 <= anls < 0.85 and vqa_accuracy == 0.0):
        return "E1", f"partial_string_similarity(anls={anls:.3f})", max_agree

    return "", "needs_visual_review(E1/E2/E3)", max_agree


def sample_failures_for_domain(
    jsonl_path: Path,
    domain: str,
    n_samples: Optional[int] = 100,
    threshold: float = 0.5,
    seed: int = 42,
    manifest_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Deterministically samples failures (`score < threshold`) stratified across zero vs. partial errors.
    Pass `n_samples=None` for uncapped export of all failures.
    """
    metric_key = "anls" if domain == "docvqa" else "vqa_accuracy"
    hard_fails: List[Dict[str, Any]] = []
    partial_fails: List[Dict[str, Any]] = []
    manifest_lookup = manifest_lookup or {}

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            score = float(rec.get(metric_key, 0.0))
            if score >= threshold:
                continue

            sid = str(rec.get("sample_id", ""))
            pred = str(rec.get("prediction", ""))
            answers = [str(a) for a in (rec.get("answers") or [])]
            anls = float(rec.get("anls", 0.0))
            vqa = float(rec.get("vqa_accuracy", 0.0))

            meta = manifest_lookup.get(sid, {})
            ocr_cnt = int(meta.get("ocr_token_count", -1))
            group_key = str(meta.get("group_key", ""))
            sugg_cls, reason, max_agree = suggest_error_class(domain, pred, answers, anls, vqa, ocr_cnt)

            row = {
                "domain": domain,
                "sample_id": sid,
                "group_key": group_key,
                "ocr_token_count": ocr_cnt if ocr_cnt >= 0 else "",
                "annotator_max_agree": max_agree if domain == "textvqa" else "",
                "pred_word_count": len(pred.split()),
                "question": str(rec.get("question", "")),
                "prediction": pred,
                "ground_truths": " | ".join(answers),
                "anls": round(anls, 4),
                "vqa_accuracy": round(vqa, 4),
                "error_tier": "zero_score" if score == 0.0 else "partial_below_threshold",
                "suggested_class_E1_to_E7": sugg_cls,
                "pretag_reason": reason,
                "error_class_E1_to_E7": "",
                "notes": "",
            }
            if score == 0.0:
                hard_fails.append(row)
            else:
                partial_fails.append(row)

    total_fail = len(hard_fails) + len(partial_fails)
    if total_fail == 0:
        return []

    rng = random.Random(int(seed))
    rng.shuffle(hard_fails)
    rng.shuffle(partial_fails)

    if n_samples is None or int(n_samples) >= total_fail:
        return hard_fails + partial_fails

    target = min(int(n_samples), total_fail)
    n_partial = round(target * (len(partial_fails) / total_fail))
    if partial_fails and n_partial == 0 and target > 1:
        n_partial = 1
    n_hard = min(len(hard_fails), target - n_partial)
    n_partial = min(len(partial_fails), target - n_hard)
    selected = hard_fails[:n_hard] + partial_fails[:n_partial]
    if len(selected) < target:
        rem = hard_fails[n_hard:] + partial_fails[n_partial:]
        selected.extend(rem[: target - len(selected)])
    return selected


def export_error_worksheet(
    doc_jsonl: Optional[Path],
    text_jsonl: Optional[Path],
    out_csv: Path,
    out_jsonl: Optional[Path] = None,
    n_docvqa: Optional[int] = 100,
    n_textvqa: Optional[int] = 100,
    threshold: float = 0.5,
    seed: int = 42,
    manifest_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if doc_jsonl is not None and doc_jsonl.exists():
        rows.extend(
            sample_failures_for_domain(
                doc_jsonl, "docvqa", n_samples=n_docvqa, threshold=threshold, seed=seed, manifest_lookup=manifest_lookup
            )
        )
    if text_jsonl is not None and text_jsonl.exists():
        rows.extend(
            sample_failures_for_domain(
                text_jsonl, "textvqa", n_samples=n_textvqa, threshold=threshold, seed=seed + 1, manifest_lookup=manifest_lookup
            )
        )

    for i, row in enumerate(rows, start=1):
        row["taxonomy_id"] = f"ERR_{i:04d}" if len(rows) >= 1000 else f"ERR_{i:03d}"

    fieldnames = [
        "taxonomy_id",
        "domain",
        "sample_id",
        "group_key",
        "ocr_token_count",
        "annotator_max_agree",
        "pred_word_count",
        "question",
        "prediction",
        "ground_truths",
        "anls",
        "vqa_accuracy",
        "error_tier",
        "suggested_class_E1_to_E7",
        "pretag_reason",
        "error_class_E1_to_E7",
        "notes",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample stratified failures with E1–E7 rule pre-tagging.")
    parser.add_argument("--runs_root", default="TRAIN/ALT_THREE_SPLITS/runs")
    parser.add_argument("--model", default="smolvlm_500m")
    parser.add_argument("--namespace", default="ebs64_v2")
    parser.add_argument("--fallback_namespaces", nargs="*", default=["ebs64", "default"])
    parser.add_argument("--exp_alias", nargs="*", default=[])
    parser.add_argument("--exp", default=None, help="Single experiment shorthand (overridden by --exps if specified).")
    parser.add_argument("--exps", nargs="+", default=None, help="One or more experiments to export (e.g. --exps B4 B1 B2 B5).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_split", default="test", choices=["validation", "test"])
    parser.add_argument("--n_per_domain", type=int, default=100, help="Default count per domain when --n_docvqa / --n_textvqa are omitted (<=0 = uncapped).")
    parser.add_argument("--n_docvqa", default=None, help="Number of DocVQA failures to sample (integer, or 'all'/'0'/'-1' for uncapped).")
    parser.add_argument("--n_textvqa", default=None, help="Number of TextVQA failures to sample (integer, or 'all'/'0'/'-1' for uncapped).")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--manifest_path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--out_dir", default=None, help="Defaults to EVALUATION/ALT_THREE_SPLITS/results/{eval_split}.")
    parser.add_argument("--out_csv", default=None, help="Explicit CSV path (valid when exporting a single experiment).")
    parser.add_argument("--out_jsonl", default=None, help="Explicit JSONL path (valid when exporting a single experiment).")
    args = parser.parse_args()

    exps = args.exps if args.exps else ([args.exp] if args.exp else ["B4"])
    n_doc = parse_sample_limit(args.n_docvqa, args.n_per_domain)
    n_tv = parse_sample_limit(args.n_textvqa, args.n_per_domain)
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"EVALUATION/ALT_THREE_SPLITS/results/{args.eval_split}")
    aliases = parse_exp_aliases(args.exp_alias)
    manifest_lookup = load_manifest_lookup(
        manifest_path=Path(args.manifest_path) if args.manifest_path else None,
        split_filter=args.eval_split,
    )

    if n_doc is None or n_tv is None:
        tag = f"doc_{n_doc or 'all'}_tv_{n_tv or 'all'}"
        if n_doc is None and n_tv is None:
            tag = "all"
    else:
        tag = str(n_doc + n_tv)

    for exp in exps:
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
        run_dir = res["run_dir"]
        if run_dir is None:
            print(f"[SKIP] Missing {args.eval_split} predictions for {exp}")
            continue

        doc_p = run_dir / f"preds_{args.eval_split}_docvqa.jsonl"
        tv_p = run_dir / f"preds_{args.eval_split}_textvqa.jsonl"
        csv_p = Path(args.out_csv) if (args.out_csv and len(exps) == 1) else (out_dir / f"error_taxonomy_{tag}_{exp}.csv")
        jsonl_p = Path(args.out_jsonl) if (args.out_jsonl and len(exps) == 1) else (out_dir / f"error_taxonomy_{tag}_{exp}.jsonl")

        rows = export_error_worksheet(
            doc_jsonl=doc_p,
            text_jsonl=tv_p,
            out_csv=csv_p,
            out_jsonl=jsonl_p,
            n_docvqa=n_doc,
            n_textvqa=n_tv,
            threshold=args.threshold,
            seed=args.sample_seed,
            manifest_lookup=manifest_lookup,
        )
        sugg_cnt = sum(1 for r in rows if r["suggested_class_E1_to_E7"])
        print(f"[{args.eval_split}] {exp}: exported {len(rows)} failures ({sugg_cnt} auto-pretagged) -> {csv_p}")


if __name__ == "__main__":
    main()
