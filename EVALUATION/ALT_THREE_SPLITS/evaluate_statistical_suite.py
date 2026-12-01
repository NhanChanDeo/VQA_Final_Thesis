"""
Offline Phase D Statistical Evaluation Suite for CrossVQA (ALT_THREE_SPLITS).

Consumes per-sample `preds_{eval_split}_{docvqa,textvqa}.jsonl` files and computes:
  - DocVQA ANLS & TextVQA VQA Accuracy + Harmonic Mean
  - Sample-level 95% Bootstrap Confidence Intervals (B = 1,000)
  - Cluster-aware Block Bootstrap 95% CIs grouped by `group_key` (ucsf_document_id / image_id)
  - All-pairs Two-Sided Paired Permutation Significance Tests (p < 0.05) across shared sample_ids
  - Transfer Gain (TG vs. B1) and Forgetting Rate (FR vs. B2)
  - Split-isolated outputs under `EVALUATION/ALT_THREE_SPLITS/results/{eval_split}/`

Usage:
    python EVALUATION/ALT_THREE_SPLITS/evaluate_statistical_suite.py \
        --model smolvlm_500m --namespace ebs64_v2 --seed 42 --eval_split validation
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = _EVAL_DIR.parents[1]
for _p in (str(REPO_ROOT), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _eval_common import (  # noqa: E402
    DEFAULT_MANIFEST_PATH,
    EXP_FOLDER_MAP,
    load_manifest_lookup,
    parse_exp_aliases,
    resolve_run_dir,
    resolve_run_with_fallback,
)
from TRAIN.src.metrics import compute_anls, compute_forgetting_rate, compute_transfer_gain, compute_vqa_accuracy  # noqa: E402

DEFAULT_EXPS = ["Z0", "B1", "B2", "B3", "B4", "B5", "M1", "M2", "M3"]


def load_jsonl_scores(jsonl_path: Path) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Loads sample_ids, ANLS scores, and VQA Accuracy scores from a predictions JSONL file."""
    sample_ids: List[str] = []
    anls_vals: List[float] = []
    vqa_vals: List[float] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = str(rec.get("sample_id") or idx)
            if "anls" in rec and "vqa_accuracy" in rec:
                anls = float(rec["anls"])
                vqa = float(rec["vqa_accuracy"])
            else:
                pred = rec.get("prediction", "")
                answers = rec.get("answers", [])
                anls = compute_anls(pred, answers)
                vqa = compute_vqa_accuracy(pred, answers)
            sample_ids.append(sid)
            anls_vals.append(anls)
            vqa_vals.append(vqa)

    return sample_ids, np.asarray(anls_vals, dtype=np.float64), np.asarray(vqa_vals, dtype=np.float64)


def bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Computes percentile 95% bootstrap CI over 1D sample scores."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "half_width": 0.0, "n": 0}
    point = float(arr.mean())
    if n == 1 or n_bootstrap <= 0:
        return {"mean": point, "ci_low": point, "ci_high": point, "half_width": 0.0, "n": n}

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_bootstrap), dtype=np.float64)
    chunk = 250
    for start in range(0, int(n_bootstrap), chunk):
        cur = min(chunk, int(n_bootstrap) - start)
        idx = rng.integers(0, n, size=(cur, n))
        boot_means[start : start + cur] = arr[idx].mean(axis=1)

    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return {
        "mean": round(point, 6),
        "ci_low": round(low, 6),
        "ci_high": round(high, 6),
        "half_width": round((high - low) / 2.0, 6),
        "n": int(n),
    }


def cluster_bootstrap_ci(
    values: np.ndarray,
    sample_ids: Sequence[str],
    manifest_lookup: Dict[str, Dict[str, Any]],
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Optional[Dict[str, float]]:
    """
    Computes cluster-resampled 95% bootstrap CI grouped by `group_key`
    (ucsf_document_id for DocVQA; image_id for TextVQA), directly capturing
    within-cluster correlation (Design Effect Eq. 2.8).
    """
    if not manifest_lookup or len(values) == 0:
        return None

    arr = np.asarray(values, dtype=np.float64)
    group_map: Dict[str, int] = {}
    g_ids: List[int] = []
    matched = 0
    for sid in sample_ids:
        meta = manifest_lookup.get(str(sid))
        if meta is not None:
            gk = meta["group_key"]
            matched += 1
        else:
            gk = str(sid)
        if gk not in group_map:
            group_map[gk] = len(group_map)
        g_ids.append(group_map[gk])

    if matched == 0:
        return None

    g_arr = np.asarray(g_ids, dtype=np.int64)
    n_clusters = len(group_map)
    cluster_sums = np.bincount(g_arr, weights=arr, minlength=n_clusters)
    cluster_cnts = np.bincount(g_arr, minlength=n_clusters).astype(np.float64)

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_bootstrap), dtype=np.float64)
    chunk = 250
    for start in range(0, int(n_bootstrap), chunk):
        cur = min(chunk, int(n_bootstrap) - start)
        draw = rng.integers(0, n_clusters, size=(cur, n_clusters))
        tot_sum = cluster_sums[draw].sum(axis=1)
        tot_cnt = np.maximum(cluster_cnts[draw].sum(axis=1), 1.0)
        boot_means[start : start + cur] = tot_sum / tot_cnt

    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    cluster_hw = (high - low) / 2.0
    return {
        "cluster_ci_low": round(low, 6),
        "cluster_ci_high": round(high, 6),
        "cluster_half_width": round(cluster_hw, 6),
        "n_clusters": int(n_clusters),
        "mean_cluster_size": round(float(len(arr) / max(n_clusters, 1)), 4),
    }


def _align_paired_scores(
    ids_a: Sequence[str],
    vals_a: np.ndarray,
    ids_b: Sequence[str],
    vals_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(ids_a) == len(ids_b) and list(ids_a) == list(ids_b):
        return np.asarray(vals_a, dtype=np.float64), np.asarray(vals_b, dtype=np.float64)
    map_b = {sid: float(v) for sid, v in zip(ids_b, vals_b)}
    aligned_a, aligned_b = [], []
    for sid, va in zip(ids_a, vals_a):
        if sid in map_b:
            aligned_a.append(float(va))
            aligned_b.append(map_b[sid])
    return np.asarray(aligned_a, dtype=np.float64), np.asarray(aligned_b, dtype=np.float64)


def paired_permutation_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_permutations: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Two-sided paired sign-flip permutation test on aligned sample-level scores (A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Aligned score arrays must be non-empty and equal length, got {len(a)} and {len(b)}.")

    diffs = a - b
    obs = float(diffs.mean())
    wins_a = int(np.sum(diffs > 1e-9))
    ties = int(np.sum(np.abs(diffs) <= 1e-9))
    wins_b = int(np.sum(diffs < -1e-9))

    if np.allclose(diffs, 0.0):
        return {"delta": 0.0, "p_value": 1.0, "n": int(len(diffs)), "wins_a": wins_a, "ties": ties, "wins_b": wins_b}

    rng = np.random.default_rng(int(seed))
    abs_obs = abs(obs) - 1e-12
    exceed = 0
    chunk = 500
    for start in range(0, int(n_permutations), chunk):
        cur = min(chunk, int(n_permutations) - start)
        signs = rng.choice((-1.0, 1.0), size=(cur, len(diffs)))
        perm_means = (signs * diffs[None, :]).mean(axis=1)
        exceed += int(np.sum(np.abs(perm_means) >= abs_obs))

    p_val = float((exceed + 1) / (int(n_permutations) + 1))
    return {
        "delta": round(obs, 6),
        "p_value": round(p_val, 6),
        "n": int(len(diffs)),
        "wins_a": wins_a,
        "ties": ties,
        "wins_b": wins_b,
    }


def _compute_all_pairs_table(
    rows: List[Dict[str, Any]],
    domain: str,
    n_permutations: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Computes ordered all-pairs permutation significance tests (delta = B - A)."""
    id_key = "doc_ids" if domain == "docvqa" else "tv_ids"
    val_key = "doc_anls" if domain == "docvqa" else "tv_vqa"
    pairs: List[Dict[str, Any]] = []

    for i, rec_a in enumerate(rows):
        for j, rec_b in enumerate(rows):
            if i == j:
                continue
            a_vals, b_vals = _align_paired_scores(
                rec_a["_raw"][id_key], rec_a["_raw"][val_key],
                rec_b["_raw"][id_key], rec_b["_raw"][val_key],
            )
            if len(a_vals) == 0:
                continue
            res = paired_permutation_test(b_vals, a_vals, n_permutations=n_permutations, seed=seed + i * 31 + j)
            pairs.append({
                "domain": domain,
                "metric": "anls" if domain == "docvqa" else "vqa_accuracy",
                "exp_a": rec_a["exp"],
                "exp_b": rec_b["exp"],
                "label_a": rec_a["label"],
                "label_b": rec_b["label"],
                "n_aligned": res["n"],
                "mean_a": round(float(a_vals.mean()), 6),
                "mean_b": round(float(b_vals.mean()), 6),
                "delta_b_minus_a": res["delta"],
                "p_value": res["p_value"],
                "significant_005": bool(res["p_value"] < 0.05),
                "wins_b": res["wins_a"],
                "ties": res["ties"],
                "wins_a": res["wins_b"],
            })
    return pairs


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _fmt_pct_ci(stat: Dict[str, float]) -> str:
    base = f"{100.0 * stat['mean']:.2f} [{100.0 * stat['ci_low']:.2f}, {100.0 * stat['ci_high']:.2f}]"
    if "cluster_ci_low" in stat:
        base += f" (cl. ±{100.0 * stat['cluster_half_width']:.2f})"
    return base


def _fmt_latex_ci(stat: Dict[str, float]) -> str:
    return f"{100.0 * stat['mean']:.2f} $\\pm$ {100.0 * stat['half_width']:.2f}"


def render_markdown_table(rows: List[Dict[str, Any]]) -> str:
    header = (
        "| Run | Namespace / Alias | DocVQA ANLS (95% CI) | TextVQA VQA-Acc (95% CI) | Harmonic Mean | "
        "TG vs B1 ($p$) | FR vs B2 ($p$) |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    for r in rows:
        ns_tag = r["source_namespace"]
        if r.get("alias_applied"):
            ns_tag = f"{ns_tag} (alias: {r['resolved_spec']})"
        tg = f"{100.0 * r['tg_vs_b1']['delta']:+.2f} (p={r['tg_vs_b1']['p_value']:.4f})" if "tg_vs_b1" in r else "—"
        fr = f"{100.0 * r['fr_vs_b2']['delta']:+.2f} (p={r['fr_vs_b2']['p_value']:.4f})" if "fr_vs_b2" in r else "—"
        lines.append(
            f"| {r['label']} | {ns_tag} | {_fmt_pct_ci(r['docvqa_anls'])} | {_fmt_pct_ci(r['textvqa_vqa_accuracy'])} | "
            f"{100.0 * r['harmonic_mean']:.2f} | {tg} | {fr} |"
        )
    return "\n".join(lines) + "\n"


def render_latex_table(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Experiment & DocVQA ANLS (\\%) & TextVQA Acc (\\%) & Harmonic Mean & TG vs. B1 & FR vs. B2 \\\\",
        "\\midrule",
    ]
    for r in rows:
        tg = f"{100.0 * r['tg_vs_b1']['delta']:+.2f}" if "tg_vs_b1" in r else "--"
        fr = f"{100.0 * r['fr_vs_b2']['delta']:+.2f}" if "fr_vs_b2" in r else "--"
        lines.append(
            f"{r['label']} & {_fmt_latex_ci(r['docvqa_anls'])} & {_fmt_latex_ci(r['textvqa_vqa_accuracy'])} & "
            f"{100.0 * r['harmonic_mean']:.2f} & {tg} & {fr} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def run_suite(
    runs_root: Path,
    model: str,
    namespace: str,
    seed: int,
    eval_split: str,
    exps: List[str],
    few_shot_pcts: List[int],
    few_shot_exps: List[str],
    n_bootstrap: int,
    n_permutations: int,
    boot_seed: int,
    out_dir: Path,
    aliases: Optional[Dict[str, str]] = None,
    fallback_namespaces: Optional[Sequence[str]] = None,
    strict_exps: bool = False,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_lookup = load_manifest_lookup(manifest_path=manifest_path, split_filter=eval_split)
    loaded: Dict[Tuple[str, int], Dict[str, Any]] = {}
    resolution_log: List[Dict[str, Any]] = []

    def _try_load(exp: str, pct: int) -> Optional[Dict[str, Any]]:
        res = resolve_run_with_fallback(
            runs_root=runs_root,
            model=model,
            namespace=namespace,
            exp=exp,
            seed=seed,
            few_shot_pct=pct,
            eval_split=eval_split,
            aliases=aliases,
            fallback_namespaces=fallback_namespaces,
        )
        run_dir: Optional[Path] = res["run_dir"]
        resolution_log.append({
            "exp": exp,
            "few_shot_pct": pct,
            "resolved_spec": res["resolved_spec"],
            "alias_applied": res["alias_applied"],
            "source_namespace": res["source_namespace"],
            "used_fallback": res["used_fallback"],
            "status": "loaded" if run_dir is not None else "missing",
            "run_dir": str(run_dir.relative_to(REPO_ROOT).as_posix()) if run_dir is not None and run_dir.is_relative_to(REPO_ROOT) else str(run_dir),
        })
        if run_dir is None:
            if strict_exps and pct == 100:
                raise FileNotFoundError(
                    f"Missing predictions for exp='{exp}' (resolved='{res['resolved_spec']}', split='{eval_split}') under {runs_root}/{model}."
                )
            return None

        doc_p = run_dir / f"preds_{eval_split}_docvqa.jsonl"
        tv_p = run_dir / f"preds_{eval_split}_textvqa.jsonl"
        doc_ids, doc_anls, doc_vqa = load_jsonl_scores(doc_p)
        tv_ids, tv_anls, tv_vqa = load_jsonl_scores(tv_p)

        doc_stat = bootstrap_ci(doc_anls, n_bootstrap=n_bootstrap, seed=boot_seed)
        doc_vqa_stat = bootstrap_ci(doc_vqa, n_bootstrap=n_bootstrap, seed=boot_seed + 2)
        tv_anls_stat = bootstrap_ci(tv_anls, n_bootstrap=n_bootstrap, seed=boot_seed + 3)
        tv_stat = bootstrap_ci(tv_vqa, n_bootstrap=n_bootstrap, seed=boot_seed + 1)

        doc_cl = cluster_bootstrap_ci(doc_anls, doc_ids, manifest_lookup, n_bootstrap=n_bootstrap, seed=boot_seed + 500)
        if doc_cl:
            doc_stat.update(doc_cl)
        tv_cl = cluster_bootstrap_ci(tv_vqa, tv_ids, manifest_lookup, n_bootstrap=n_bootstrap, seed=boot_seed + 501)
        if tv_cl:
            tv_stat.update(tv_cl)

        hm = (2.0 * doc_stat["mean"] * tv_stat["mean"]) / max(doc_stat["mean"] + tv_stat["mean"], 1e-8)
        return {
            "label": f"{exp} ({pct}%)" if pct < 100 else exp,
            "exp": exp,
            "resolved_spec": res["resolved_spec"],
            "alias_applied": res["alias_applied"],
            "source_namespace": res["source_namespace"],
            "used_fallback": res["used_fallback"],
            "few_shot_pct": pct,
            "run_dir": str(run_dir.relative_to(REPO_ROOT).as_posix()) if run_dir.is_relative_to(REPO_ROOT) else str(run_dir),
            "docvqa_anls": doc_stat,
            "docvqa_vqa_accuracy": doc_vqa_stat,
            "textvqa_anls": tv_anls_stat,
            "textvqa_vqa_accuracy": tv_stat,
            "harmonic_mean": round(float(hm), 6),
            "_raw": {"doc_ids": doc_ids, "doc_anls": doc_anls, "tv_ids": tv_ids, "tv_vqa": tv_vqa},
        }

    for exp in exps:
        item = _try_load(exp, 100)
        if item is not None:
            loaded[(exp, 100)] = item

    for exp in few_shot_exps:
        for pct in few_shot_pcts:
            if (exp, int(pct)) not in loaded:
                item = _try_load(exp, int(pct))
                if item is not None:
                    loaded[(exp, int(pct))] = item

    b1_full = loaded.get(("B1", 100))
    b2_full = loaded.get(("B2", 100))

    main_rows: List[Dict[str, Any]] = []
    for exp in exps:
        rec = loaded.get((exp, 100))
        if rec is None:
            continue
        if b1_full is not None and exp != "B1":
            a_tv, b_tv = _align_paired_scores(
                rec["_raw"]["tv_ids"], rec["_raw"]["tv_vqa"],
                b1_full["_raw"]["tv_ids"], b1_full["_raw"]["tv_vqa"],
            )
            if len(a_tv) > 0:
                perm = paired_permutation_test(a_tv, b_tv, n_permutations=n_permutations, seed=boot_seed)
                perm["tg_point"] = round(compute_transfer_gain(rec["textvqa_vqa_accuracy"]["mean"], b1_full["textvqa_vqa_accuracy"]["mean"]), 6)
                rec["tg_vs_b1"] = perm
        if b2_full is not None and exp != "B2":
            a_doc, b_doc = _align_paired_scores(
                b2_full["_raw"]["doc_ids"], b2_full["_raw"]["doc_anls"],
                rec["_raw"]["doc_ids"], rec["_raw"]["doc_anls"],
            )
            if len(a_doc) > 0:
                perm = paired_permutation_test(a_doc, b_doc, n_permutations=n_permutations, seed=boot_seed + 10)
                perm["fr_point"] = round(compute_forgetting_rate(b2_full["docvqa_anls"]["mean"], rec["docvqa_anls"]["mean"]), 6)
                rec["fr_vs_b2"] = perm
        main_rows.append(rec)

    fs_rows: List[Dict[str, Any]] = []
    for pct in sorted(set(int(p) for p in few_shot_pcts)):
        b1_pct = loaded.get(("B1", pct))
        for exp in few_shot_exps:
            src_rec = loaded.get((exp, pct))
            if src_rec is None:
                continue
            rec = {k: v for k, v in src_rec.items() if k != "_raw"}
            if b1_pct is not None and exp != "B1":
                a_tv, b_tv = _align_paired_scores(
                    src_rec["_raw"]["tv_ids"], src_rec["_raw"]["tv_vqa"],
                    b1_pct["_raw"]["tv_ids"], b1_pct["_raw"]["tv_vqa"],
                )
                if len(a_tv) > 0:
                    perm = paired_permutation_test(a_tv, b_tv, n_permutations=n_permutations, seed=boot_seed + pct)
                    perm["tg_point"] = round(
                        compute_transfer_gain(src_rec["textvqa_vqa_accuracy"]["mean"], b1_pct["textvqa_vqa_accuracy"]["mean"]), 6
                    )
                    rec["tg_vs_b1"] = perm
            if b2_full is not None and exp != "B2" and "fr_vs_b2" not in rec:
                a_doc, b_doc = _align_paired_scores(
                    b2_full["_raw"]["doc_ids"], b2_full["_raw"]["doc_anls"],
                    src_rec["_raw"]["doc_ids"], src_rec["_raw"]["doc_anls"],
                )
                if len(a_doc) > 0:
                    perm = paired_permutation_test(a_doc, b_doc, n_permutations=n_permutations, seed=boot_seed + 100 + pct)
                    perm["fr_point"] = round(
                        compute_forgetting_rate(b2_full["docvqa_anls"]["mean"], src_rec["docvqa_anls"]["mean"]), 6
                    )
                    rec["fr_vs_b2"] = perm
            fs_rows.append(rec)

    all_pairs_doc = _compute_all_pairs_table(main_rows, "docvqa", n_permutations=n_permutations, seed=boot_seed + 200)
    all_pairs_tv = _compute_all_pairs_table(main_rows, "textvqa", n_permutations=n_permutations, seed=boot_seed + 400)
    if all_pairs_doc:
        _write_csv(out_dir / "pairwise_significance_docvqa.csv", all_pairs_doc)
    if all_pairs_tv:
        _write_csv(out_dir / "pairwise_significance_textvqa.csv", all_pairs_tv)

    def _strip_raw(row_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{k: v for k, v in r.items() if k != "_raw"} for r in row_list]

    summary = {
        "model": model,
        "namespace": namespace,
        "fallback_namespaces": list(fallback_namespaces or ()),
        "aliases": aliases or {},
        "seed": seed,
        "eval_split": eval_split,
        "n_bootstrap": n_bootstrap,
        "n_permutations": n_permutations,
        "cluster_bootstrap_enabled": bool(manifest_lookup),
        "resolution_log": resolution_log,
        "main_results": _strip_raw(main_rows),
        "few_shot_results": _strip_raw(fs_rows),
    }
    (out_dir / "statistical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if main_rows:
        (out_dir / "main_results_table.md").write_text(render_markdown_table(main_rows), encoding="utf-8")
        (out_dir / "main_results_table.tex").write_text(render_latex_table(main_rows), encoding="utf-8")
    if fs_rows:
        (out_dir / "few_shot_table.md").write_text(render_markdown_table(fs_rows), encoding="utf-8")
        (out_dir / "few_shot_table.tex").write_text(render_latex_table(fs_rows), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Phase D statistical evaluation suite.")
    parser.add_argument("--runs_root", default="TRAIN/ALT_THREE_SPLITS/runs")
    parser.add_argument("--model", default="smolvlm_500m")
    parser.add_argument("--namespace", default="ebs64_v2")
    parser.add_argument("--fallback_namespaces", nargs="*", default=["ebs64", "default"], help="Ordered fallback namespaces when an experiment is absent in --namespace.")
    parser.add_argument("--exp_alias", nargs="*", default=[], help="Logical experiment aliases, e.g. M2=M2_dual_lora_align_infonce or M1=B3.")
    parser.add_argument("--strict_exps", action="store_true", help="Raise an error if any requested --exps run is missing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_split", default="test", choices=["validation", "test"])
    parser.add_argument("--exps", nargs="+", default=DEFAULT_EXPS)
    parser.add_argument("--few_shot_pcts", nargs="+", type=int, default=[1, 5, 10, 25, 100])
    parser.add_argument("--few_shot_exps", nargs="+", default=["B1", "B4"])
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--n_permutations", type=int, default=2000)
    parser.add_argument("--boot_seed", type=int, default=42)
    parser.add_argument("--manifest_path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--out_dir", default=None, help="Output directory (defaults to EVALUATION/ALT_THREE_SPLITS/results/{eval_split}).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"EVALUATION/ALT_THREE_SPLITS/results/{args.eval_split}")
    aliases = parse_exp_aliases(args.exp_alias)

    summary = run_suite(
        runs_root=Path(args.runs_root),
        model=args.model,
        namespace=args.namespace,
        seed=args.seed,
        eval_split=args.eval_split,
        exps=args.exps,
        few_shot_pcts=args.few_shot_pcts,
        few_shot_exps=args.few_shot_exps,
        n_bootstrap=args.n_bootstrap,
        n_permutations=args.n_permutations,
        boot_seed=args.boot_seed,
        out_dir=out_dir,
        aliases=aliases,
        fallback_namespaces=args.fallback_namespaces,
        strict_exps=args.strict_exps,
        manifest_path=Path(args.manifest_path) if args.manifest_path else None,
    )
    loaded_exps = [r["exp"] for r in summary["main_results"]]
    skipped = [r["exp"] for r in summary["resolution_log"] if r["status"] == "missing" and r["few_shot_pct"] == 100]
    print(
        f"[{args.eval_split}] Evaluated {len(loaded_exps)} main runs {loaded_exps} "
        f"(skipped missing: {skipped}; few-shot: {len(summary['few_shot_results'])}) -> {out_dir}"
    )


if __name__ == "__main__":
    main()
