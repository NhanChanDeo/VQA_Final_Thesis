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
import zlib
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

DEFAULT_EXPS = [
    "Z0",
    "B1",
    "B2",
    "B3",
    "B3_2ep",
    "B4",
    "B5",
    "B6",
    "B6_soft",
    "Oracle_B2_B1",
    "M1",
    "M1_hard",
    "Oracle_B5_B4",
    "M2",
    "M3",
]

ORACLE_SPECS: Dict[str, Tuple[str, str, str]] = {
    "Oracle_B2_B1": ("B2", "B1", "Oracle(B2, B1)"),
    "Oracle_B5_B4": ("B5", "B4", "Oracle(B5, B4)"),
}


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


def _align_paired_ids_and_scores(
    ids_a: Sequence[str],
    vals_a: np.ndarray,
    ids_b: Sequence[str],
    vals_b: np.ndarray,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    if len(ids_a) == len(ids_b) and list(ids_a) == list(ids_b):
        return [str(s) for s in ids_a], np.asarray(vals_a, dtype=np.float64), np.asarray(vals_b, dtype=np.float64)
    map_b = {str(sid): float(v) for sid, v in zip(ids_b, vals_b)}
    aligned_ids, aligned_a, aligned_b = [], [], []
    for sid, va in zip(ids_a, vals_a):
        s_sid = str(sid)
        if s_sid in map_b:
            aligned_ids.append(s_sid)
            aligned_a.append(float(va))
            aligned_b.append(map_b[s_sid])
    return aligned_ids, np.asarray(aligned_a, dtype=np.float64), np.asarray(aligned_b, dtype=np.float64)


def _align_paired_scores(
    ids_a: Sequence[str],
    vals_a: np.ndarray,
    ids_b: Sequence[str],
    vals_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    _, a, b = _align_paired_ids_and_scores(ids_a, vals_a, ids_b, vals_b)
    return a, b


def paired_permutation_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_permutations: int = 2000,
    seed: int = 42,
    sample_ids: Optional[Sequence[str]] = None,
    manifest_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Two-sided paired sign-flip permutation test on aligned scores (A - B).
    Uses cluster-level sign flips grouped by `group_key` (ucsf_document_id / image_id)
    as the primary p-value when `sample_ids` and `manifest_lookup` are available,
    while also recording the sample-level i.i.d. sign-flip p-value for comparison.
    """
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
        return {
            "delta": 0.0,
            "p_value": 1.0,
            "sample_p_value": 1.0,
            "n": int(len(diffs)),
            "wins_a": wins_a,
            "ties": ties,
            "wins_b": wins_b,
        }

    rng = np.random.default_rng(int(seed))
    abs_obs = abs(obs) - 1e-12
    exceed_sample = 0
    chunk = 500
    n_total = float(len(diffs))
    for start in range(0, int(n_permutations), chunk):
        cur = min(chunk, int(n_permutations) - start)
        signs = rng.integers(0, 2, size=(cur, len(diffs)), dtype=np.int8) * 2.0 - 1.0
        perm_means = (signs @ diffs) / n_total
        exceed_sample += int(np.sum(np.abs(perm_means) >= abs_obs))

    sample_p = float((exceed_sample + 1) / (int(n_permutations) + 1))

    cluster_p: Optional[float] = None
    n_clusters: Optional[int] = None
    if sample_ids is not None and manifest_lookup:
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
        if matched > 0:
            n_clusters = len(group_map)
            g_arr = np.asarray(g_ids, dtype=np.int64)
            cluster_diff_sums = np.bincount(g_arr, weights=diffs, minlength=n_clusters)
            cl_rng = np.random.default_rng(int(seed) + 17)
            exceed_cl = 0
            for start in range(0, int(n_permutations), chunk):
                cur = min(chunk, int(n_permutations) - start)
                cl_signs = cl_rng.integers(0, 2, size=(cur, n_clusters), dtype=np.int8) * 2.0 - 1.0
                perm_means = (cl_signs @ cluster_diff_sums) / n_total
                exceed_cl += int(np.sum(np.abs(perm_means) >= abs_obs))
            cluster_p = float((exceed_cl + 1) / (int(n_permutations) + 1))

    primary_p = cluster_p if cluster_p is not None else sample_p

    # Paired cluster (or sample) bootstrap CI of difference + TOST equivalence checks (±2.0% and ±2.5%)
    delta_ci_low: Optional[float] = None
    delta_ci_high: Optional[float] = None
    tost_p_020: Optional[float] = None
    tost_p_025: Optional[float] = None
    boot_b = min(max(int(n_permutations), 2000), 5000)
    ci_rng = np.random.default_rng(int(seed) + 31)
    boot_diffs: Optional[np.ndarray] = None
    if sample_ids is not None and manifest_lookup and n_clusters is not None and matched > 0:
        g_arr_ci = np.asarray(g_ids, dtype=np.int64)
        cl_sums_ci = np.bincount(g_arr_ci, weights=diffs, minlength=n_clusters)
        cl_cnts_ci = np.bincount(g_arr_ci, minlength=n_clusters).astype(np.float64)
        bd_parts = []
        for start in range(0, boot_b, chunk):
            cur = min(chunk, boot_b - start)
            draws = ci_rng.integers(0, n_clusters, size=(cur, n_clusters))
            bd_parts.append(cl_sums_ci[draws].sum(axis=1) / np.maximum(cl_cnts_ci[draws].sum(axis=1), 1.0))
        boot_diffs = np.concatenate(bd_parts)
    elif len(diffs) > 1:
        bd_parts = []
        for start in range(0, boot_b, chunk):
            cur = min(chunk, boot_b - start)
            draws = ci_rng.integers(0, len(diffs), size=(cur, len(diffs)))
            bd_parts.append(diffs[draws].mean(axis=1))
        boot_diffs = np.concatenate(bd_parts)

    if boot_diffs is not None and len(boot_diffs) > 0:
        delta_ci_low = round(float(np.quantile(boot_diffs, 0.025)), 6)
        delta_ci_high = round(float(np.quantile(boot_diffs, 0.975)), 6)
        tost_p_020 = round(float(max(np.mean(boot_diffs <= -0.020), np.mean(boot_diffs >= 0.020))), 6)
        tost_p_025 = round(float(max(np.mean(boot_diffs <= -0.025), np.mean(boot_diffs >= 0.025))), 6)

    out: Dict[str, Any] = {
        "delta": round(obs, 6),
        "p_value": round(primary_p, 6),
        "sample_p_value": round(sample_p, 6),
        "n": int(len(diffs)),
        "wins_a": wins_a,
        "ties": ties,
        "wins_b": wins_b,
    }
    if delta_ci_low is not None and delta_ci_high is not None:
        out["delta_ci_low"] = delta_ci_low
        out["delta_ci_high"] = delta_ci_high
        out["tost_p_020"] = tost_p_020
        out["tost_p_025"] = tost_p_025
    if cluster_p is not None and n_clusters is not None:
        out["cluster_p_value"] = round(cluster_p, 6)
        out["n_clusters"] = int(n_clusters)
    return out


def _canonical_pair_seed(domain: str, key_a: str, key_b: str, boot_seed: int) -> int:
    lo, hi = sorted((str(key_a), str(key_b)))
    token = f"{domain}:{lo}:{hi}".encode("utf-8")
    return int((zlib.crc32(token) ^ int(boot_seed)) & 0x7FFFFFFF)


def _cached_paired_test(
    pair_cache: Dict[Tuple[str, str, str], Dict[str, Any]],
    domain: str,
    spec_target: str,
    ids_target: Sequence[str],
    vals_target: np.ndarray,
    spec_base: str,
    ids_base: Sequence[str],
    vals_base: np.ndarray,
    n_permutations: int,
    boot_seed: int,
    manifest_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Computes (target - base) exactly once per unordered canonical pair `(lo, hi)`
    so `tg_vs_b1` / `fr_vs_b2` and all `pairwise_significance_*.csv` entries share
    bit-identical p-values and strictly satisfy p(A, B) == p(B, A).
    """
    lo, hi = sorted((str(spec_target), str(spec_base)))
    cache_key = (domain, lo, hi)
    if cache_key not in pair_cache:
        if lo == str(spec_base):
            ids_lo, v_lo, ids_hi, v_hi = ids_base, vals_base, ids_target, vals_target
        else:
            ids_lo, v_lo, ids_hi, v_hi = ids_target, vals_target, ids_base, vals_base
        aligned_ids, a_lo, b_hi = _align_paired_ids_and_scores(ids_lo, v_lo, ids_hi, v_hi)
        if len(a_lo) == 0:
            return None
        pair_cache[cache_key] = paired_permutation_test(
            b_hi,
            a_lo,
            n_permutations=n_permutations,
            seed=_canonical_pair_seed(domain, lo, hi, boot_seed),
            sample_ids=aligned_ids,
            manifest_lookup=manifest_lookup,
        )

    base_res = pair_cache[cache_key]
    res = dict(base_res)
    if str(spec_target) == lo and str(spec_base) == hi:
        # Caller requested (lo - hi), whereas cache stores (hi - lo)
        res["delta"] = round(-float(base_res["delta"]), 6)
        res["wins_a"] = int(base_res["wins_b"])
        res["wins_b"] = int(base_res["wins_a"])
        if "delta_ci_low" in base_res and "delta_ci_high" in base_res:
            res["delta_ci_low"] = round(-float(base_res["delta_ci_high"]), 6)
            res["delta_ci_high"] = round(-float(base_res["delta_ci_low"]), 6)
    return res


def _compute_all_pairs_table(
    rows: List[Dict[str, Any]],
    domain: str,
    n_permutations: int,
    seed: int,
    manifest_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
    pair_cache: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Computes ordered all-pairs cluster-level permutation significance tests (delta = B - A)."""
    id_key = "doc_ids" if domain == "docvqa" else "tv_ids"
    val_key = "doc_anls" if domain == "docvqa" else "tv_vqa"
    cache = pair_cache if pair_cache is not None else {}
    pairs: List[Dict[str, Any]] = []

    for i, rec_a in enumerate(rows):
        for j, rec_b in enumerate(rows):
            if i == j:
                continue
            spec_a = f"{rec_a['exp']}@{rec_a.get('few_shot_pct', 100)}"
            spec_b = f"{rec_b['exp']}@{rec_b.get('few_shot_pct', 100)}"
            _, a_vals, b_vals = _align_paired_ids_and_scores(
                rec_a["_raw"][id_key], rec_a["_raw"][val_key],
                rec_b["_raw"][id_key], rec_b["_raw"][val_key],
            )
            res = _cached_paired_test(
                pair_cache=cache,
                domain=domain,
                spec_target=spec_b,
                ids_target=rec_b["_raw"][id_key],
                vals_target=rec_b["_raw"][val_key],
                spec_base=spec_a,
                ids_base=rec_a["_raw"][id_key],
                vals_base=rec_a["_raw"][val_key],
                n_permutations=n_permutations,
                boot_seed=seed,
                manifest_lookup=manifest_lookup,
            )
            if res is None:
                continue
            pairs.append({
                "domain": domain,
                "metric": "anls" if domain == "docvqa" else "vqa_accuracy",
                "exp_a": rec_a["exp"],
                "exp_b": rec_b["exp"],
                "label_a": rec_a["label"],
                "label_b": rec_b["label"],
                "n_aligned": res["n"],
                "n_clusters": res.get("n_clusters", res["n"]),
                "mean_a": round(float(a_vals.mean()), 6),
                "mean_b": round(float(b_vals.mean()), 6),
                "delta_b_minus_a": res["delta"],
                "delta_ci_low": res.get("delta_ci_low"),
                "delta_ci_high": res.get("delta_ci_high"),
                "p_value": res["p_value"],
                "sample_p_value": res["sample_p_value"],
                "tost_p_020": res.get("tost_p_020"),
                "tost_p_025": res.get("tost_p_025"),
                "significant_005": bool(res["p_value"] < 0.05),
                "wins_b": res["wins_a"],
                "ties": res["ties"],
                "wins_a": res["wins_b"],
            })
    return pairs


def compute_harmonic_mean_bootstrap_and_pairs(
    rows: List[Dict[str, Any]],
    manifest_lookup: Optional[Dict[str, Dict[str, Any]]],
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Computes paired Cluster Block Bootstrap 95% CIs for Harmonic Mean (HM) and
    all-pairs two-sided Delta-HM significance tests using shared cluster resamples.
    """
    valid = [r for r in rows if len(r["_raw"]["doc_anls"]) > 0 and len(r["_raw"]["tv_vqa"]) > 0]
    if not valid or n_bootstrap <= 0:
        return []

    ref = valid[0]
    ref_doc_ids = list(ref["_raw"]["doc_ids"])
    ref_tv_ids = list(ref["_raw"]["tv_ids"])

    def _cluster_index(ids: Sequence[str]):
        if not manifest_lookup:
            n = len(ids)
            return np.arange(n, dtype=np.int64), n, np.ones(n, dtype=np.float64), False
        gm: Dict[str, int] = {}
        gids: List[int] = []
        matched = 0
        for sid in ids:
            meta = manifest_lookup.get(str(sid))
            if meta is not None:
                gk = meta["group_key"]
                matched += 1
            else:
                gk = str(sid)
            if gk not in gm:
                gm[gk] = len(gm)
            gids.append(gm[gk])
        if matched == 0:
            n = len(ids)
            return np.arange(n, dtype=np.int64), n, np.ones(n, dtype=np.float64), False
        g_arr = np.asarray(gids, dtype=np.int64)
        n_cl = len(gm)
        cnts = np.bincount(g_arr, minlength=n_cl).astype(np.float64)
        return g_arr, n_cl, cnts, True

    g_doc, n_doc_cl, c_doc, has_doc_cl = _cluster_index(ref_doc_ids)
    g_tv, n_tv_cl, c_tv, has_tv_cl = _cluster_index(ref_tv_ids)

    rng = np.random.default_rng(int(seed) + 777)
    b_draws = int(n_bootstrap)
    doc_draws = rng.integers(0, n_doc_cl, size=(b_draws, n_doc_cl))
    tv_draws = rng.integers(0, n_tv_cl, size=(b_draws, n_tv_cl))
    doc_den = np.maximum(c_doc[doc_draws].sum(axis=1), 1.0)
    tv_den = np.maximum(c_tv[tv_draws].sum(axis=1), 1.0)

    boot_hms: Dict[str, np.ndarray] = {}
    for rec in valid:
        row_key = f"{rec['exp']}@{rec.get('few_shot_pct', 100)}"
        _, _, doc_aligned = _align_paired_ids_and_scores(
            ref_doc_ids, ref["_raw"]["doc_anls"], rec["_raw"]["doc_ids"], rec["_raw"]["doc_anls"]
        )
        _, _, tv_aligned = _align_paired_ids_and_scores(
            ref_tv_ids, ref["_raw"]["tv_vqa"], rec["_raw"]["tv_ids"], rec["_raw"]["tv_vqa"]
        )
        if len(doc_aligned) != len(ref_doc_ids) or len(tv_aligned) != len(ref_tv_ids):
            continue
        doc_cl_sum = np.bincount(g_doc, weights=doc_aligned, minlength=n_doc_cl)
        tv_cl_sum = np.bincount(g_tv, weights=tv_aligned, minlength=n_tv_cl)
        md = doc_cl_sum[doc_draws].sum(axis=1) / doc_den
        mt = tv_cl_sum[tv_draws].sum(axis=1) / tv_den
        hm_arr = (2.0 * md * mt) / np.maximum(md + mt, 1e-8)
        boot_hms[row_key] = hm_arr
        lo = float(np.quantile(hm_arr, 0.025))
        hi = float(np.quantile(hm_arr, 0.975))
        hm_ci: Dict[str, Any] = {
            "mean": round(float(rec["harmonic_mean"]), 6),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "half_width": round((hi - lo) / 2.0, 6),
        }
        if has_doc_cl and has_tv_cl:
            hm_ci.update({
                "cluster_ci_low": round(lo, 6),
                "cluster_ci_high": round(hi, 6),
                "cluster_half_width": round((hi - lo) / 2.0, 6),
                "n_doc_clusters": int(n_doc_cl),
                "n_tv_clusters": int(n_tv_cl),
            })
        rec["harmonic_mean_ci"] = hm_ci

    pairs: List[Dict[str, Any]] = []
    for i, rec_a in enumerate(valid):
        for j, rec_b in enumerate(valid):
            if i == j:
                continue
            ha = boot_hms.get(f"{rec_a['exp']}@{rec_a.get('few_shot_pct', 100)}")
            hb = boot_hms.get(f"{rec_b['exp']}@{rec_b.get('few_shot_pct', 100)}")
            if ha is None or hb is None:
                continue
            obs_delta = float(rec_b["harmonic_mean"]) - float(rec_a["harmonic_mean"])
            diff = hb - ha
            lo = float(np.quantile(diff, 0.025))
            hi = float(np.quantile(diff, 0.975))
            if np.allclose(diff, 0.0) and abs(obs_delta) < 1e-12:
                p_boot = 1.0
            else:
                # Two-sided paired null-centered cluster bootstrap test (symmetric p(A,B)==p(B,A))
                centered = diff - float(diff.mean())
                exceed = int(np.sum(np.abs(centered) >= (abs(obs_delta) - 1e-12)))
                p_boot = float((exceed + 1) / (len(diff) + 1))
            pairs.append({
                "domain": "harmonic_mean",
                "metric": "harmonic_mean",
                "exp_a": rec_a["exp"],
                "exp_b": rec_b["exp"],
                "label_a": rec_a["label"],
                "label_b": rec_b["label"],
                "n_doc_clusters": int(n_doc_cl),
                "n_tv_clusters": int(n_tv_cl),
                "hm_a": round(float(rec_a["harmonic_mean"]), 6),
                "hm_b": round(float(rec_b["harmonic_mean"]), 6),
                "delta_b_minus_a": round(obs_delta, 6),
                "delta_ci_low": round(lo, 6),
                "delta_ci_high": round(hi, 6),
                "p_value": round(p_boot, 6),
                "significant_005": bool(p_boot < 0.05),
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
    if "cluster_ci_low" in stat:
        return (
            f"{100.0 * stat['mean']:.2f} "
            f"[{100.0 * stat['cluster_ci_low']:.2f}, {100.0 * stat['cluster_ci_high']:.2f}] "
            f"(cl. ±{100.0 * stat['cluster_half_width']:.2f})"
        )
    return f"{100.0 * stat['mean']:.2f} [{100.0 * stat['ci_low']:.2f}, {100.0 * stat['ci_high']:.2f}]"


def _fmt_latex_ci(stat: Dict[str, float]) -> str:
    hw = stat.get("cluster_half_width", stat["half_width"])
    return f"{100.0 * stat['mean']:.2f} $\\pm$ {100.0 * hw:.2f}"


def render_markdown_table(rows: List[Dict[str, Any]]) -> str:
    has_cl = any("cluster_ci_low" in r.get("docvqa_anls", {}) for r in rows)
    ci_lbl = "95% Cluster CI" if has_cl else "95% CI"
    header = (
        f"| Run | Namespace / Alias | DocVQA ANLS ({ci_lbl}) | TextVQA VQA-Acc ({ci_lbl}) | Harmonic Mean ({ci_lbl}) | "
        "TG vs B1 ($p$) | FR vs B2 ($p$) |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    for r in rows:
        ns_tag = r["source_namespace"]
        if r.get("alias_applied"):
            ns_tag = f"{ns_tag} (alias: {r['resolved_spec']})"
        hm_stat = r.get("harmonic_mean_ci")
        hm_str = _fmt_pct_ci(hm_stat) if hm_stat else f"{100.0 * r['harmonic_mean']:.2f}"
        tg = f"{100.0 * r['tg_vs_b1']['delta']:+.2f} (p={r['tg_vs_b1']['p_value']:.4f})" if "tg_vs_b1" in r else "—"
        fr = f"{100.0 * r['fr_vs_b2']['delta']:+.2f} (p={r['fr_vs_b2']['p_value']:.4f})" if "fr_vs_b2" in r else "—"
        lines.append(
            f"| {r['label']} | {ns_tag} | {_fmt_pct_ci(r['docvqa_anls'])} | {_fmt_pct_ci(r['textvqa_vqa_accuracy'])} | "
            f"{hm_str} | {tg} | {fr} |"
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
        hm_stat = r.get("harmonic_mean_ci")
        hm_tex = _fmt_latex_ci(hm_stat) if hm_stat else f"{100.0 * r['harmonic_mean']:.2f}"
        tg = f"{100.0 * r['tg_vs_b1']['delta']:+.2f}" if "tg_vs_b1" in r else "--"
        fr = f"{100.0 * r['fr_vs_b2']['delta']:+.2f}" if "fr_vs_b2" in r else "--"
        lines.append(
            f"{r['label']} & {_fmt_latex_ci(r['docvqa_anls'])} & {_fmt_latex_ci(r['textvqa_vqa_accuracy'])} & "
            f"{hm_tex} & {tg} & {fr} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines) + "\n"


def _build_oracle_record(
    exp: str,
    doc_src: Dict[str, Any],
    tv_src: Dict[str, Any],
    display_label: str,
) -> Dict[str, Any]:
    doc_stat = dict(doc_src["docvqa_anls"])
    doc_vqa_stat = dict(doc_src["docvqa_vqa_accuracy"])
    tv_anls_stat = dict(tv_src["textvqa_anls"])
    tv_stat = dict(tv_src["textvqa_vqa_accuracy"])
    hm = (2.0 * doc_stat["mean"] * tv_stat["mean"]) / max(doc_stat["mean"] + tv_stat["mean"], 1e-8)
    return {
        "label": display_label,
        "exp": exp,
        "resolved_spec": f"oracle({doc_src['exp']},{tv_src['exp']})",
        "alias_applied": False,
        "source_namespace": f"{doc_src['source_namespace']}(oracle)",
        "used_fallback": False,
        "few_shot_pct": 100,
        "run_dir": f"oracle({doc_src['exp']}_doc,{tv_src['exp']}_scene)",
        "is_oracle": True,
        "docvqa_anls": doc_stat,
        "docvqa_vqa_accuracy": doc_vqa_stat,
        "textvqa_anls": tv_anls_stat,
        "textvqa_vqa_accuracy": tv_stat,
        "harmonic_mean": round(float(hm), 6),
        "_raw": {
            "doc_ids": list(doc_src["_raw"]["doc_ids"]),
            "doc_anls": np.asarray(doc_src["_raw"]["doc_anls"], dtype=np.float64),
            "tv_ids": list(tv_src["_raw"]["tv_ids"]),
            "tv_vqa": np.asarray(tv_src["_raw"]["tv_vqa"], dtype=np.float64),
        },
    }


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
        if exp in ORACLE_SPECS:
            continue
        item = _try_load(exp, 100)
        if item is not None:
            loaded[(exp, 100)] = item

    for exp in exps:
        if exp in ORACLE_SPECS and (exp, 100) not in loaded:
            doc_exp, tv_exp, lbl = ORACLE_SPECS[exp]
            doc_src = loaded.get((doc_exp, 100)) or _try_load(doc_exp, 100)
            tv_src = loaded.get((tv_exp, 100)) or _try_load(tv_exp, 100)
            if doc_src is not None and tv_src is not None:
                loaded[(exp, 100)] = _build_oracle_record(exp, doc_src, tv_src, lbl)
                resolution_log.append({
                    "exp": exp,
                    "few_shot_pct": 100,
                    "resolved_spec": f"oracle({doc_exp},{tv_exp})",
                    "alias_applied": False,
                    "source_namespace": doc_src["source_namespace"],
                    "used_fallback": False,
                    "status": "synthesized_oracle",
                    "run_dir": f"oracle({doc_exp}_doc,{tv_exp}_scene)",
                })

    for exp in few_shot_exps:
        for pct in few_shot_pcts:
            if (exp, int(pct)) not in loaded:
                item = _try_load(exp, int(pct))
                if item is not None:
                    loaded[(exp, int(pct))] = item

    b1_full = loaded.get(("B1", 100))
    b2_full = loaded.get(("B2", 100))
    pair_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    main_rows: List[Dict[str, Any]] = []
    for exp in exps:
        rec = loaded.get((exp, 100))
        if rec is None:
            continue
        if b1_full is not None and exp != "B1":
            perm = _cached_paired_test(
                pair_cache=pair_cache,
                domain="textvqa",
                spec_target=f"{exp}@100",
                ids_target=rec["_raw"]["tv_ids"],
                vals_target=rec["_raw"]["tv_vqa"],
                spec_base="B1@100",
                ids_base=b1_full["_raw"]["tv_ids"],
                vals_base=b1_full["_raw"]["tv_vqa"],
                n_permutations=n_permutations,
                boot_seed=boot_seed,
                manifest_lookup=manifest_lookup,
            )
            if perm is not None:
                perm["tg_point"] = round(compute_transfer_gain(rec["textvqa_vqa_accuracy"]["mean"], b1_full["textvqa_vqa_accuracy"]["mean"]), 6)
                rec["tg_vs_b1"] = perm
        if b2_full is not None and exp != "B2":
            perm = _cached_paired_test(
                pair_cache=pair_cache,
                domain="docvqa",
                spec_target="B2@100",
                ids_target=b2_full["_raw"]["doc_ids"],
                vals_target=b2_full["_raw"]["doc_anls"],
                spec_base=f"{exp}@100",
                ids_base=rec["_raw"]["doc_ids"],
                vals_base=rec["_raw"]["doc_anls"],
                n_permutations=n_permutations,
                boot_seed=boot_seed,
                manifest_lookup=manifest_lookup,
            )
            if perm is not None:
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
            rec = {k: v for k, v in src_rec.items()}
            if b1_pct is not None and exp != "B1":
                perm = _cached_paired_test(
                    pair_cache=pair_cache,
                    domain="textvqa",
                    spec_target=f"{exp}@{pct}",
                    ids_target=src_rec["_raw"]["tv_ids"],
                    vals_target=src_rec["_raw"]["tv_vqa"],
                    spec_base=f"B1@{pct}",
                    ids_base=b1_pct["_raw"]["tv_ids"],
                    vals_base=b1_pct["_raw"]["tv_vqa"],
                    n_permutations=n_permutations,
                    boot_seed=boot_seed,
                    manifest_lookup=manifest_lookup,
                )
                if perm is not None:
                    perm["tg_point"] = round(
                        compute_transfer_gain(src_rec["textvqa_vqa_accuracy"]["mean"], b1_pct["textvqa_vqa_accuracy"]["mean"]), 6
                    )
                    rec["tg_vs_b1"] = perm
            if b2_full is not None and exp != "B2" and "fr_vs_b2" not in rec:
                perm = _cached_paired_test(
                    pair_cache=pair_cache,
                    domain="docvqa",
                    spec_target="B2@100",
                    ids_target=b2_full["_raw"]["doc_ids"],
                    vals_target=b2_full["_raw"]["doc_anls"],
                    spec_base=f"{exp}@{pct}",
                    ids_base=src_rec["_raw"]["doc_ids"],
                    vals_base=src_rec["_raw"]["doc_anls"],
                    n_permutations=n_permutations,
                    boot_seed=boot_seed,
                    manifest_lookup=manifest_lookup,
                )
                if perm is not None:
                    perm["fr_point"] = round(
                        compute_forgetting_rate(b2_full["docvqa_anls"]["mean"], src_rec["docvqa_anls"]["mean"]), 6
                    )
                    rec["fr_vs_b2"] = perm
            fs_rows.append(rec)

    all_pairs_doc = _compute_all_pairs_table(main_rows, "docvqa", n_permutations=n_permutations, seed=boot_seed, manifest_lookup=manifest_lookup, pair_cache=pair_cache)
    all_pairs_tv = _compute_all_pairs_table(main_rows, "textvqa", n_permutations=n_permutations, seed=boot_seed, manifest_lookup=manifest_lookup, pair_cache=pair_cache)
    all_pairs_hm = compute_harmonic_mean_bootstrap_and_pairs(main_rows, manifest_lookup=manifest_lookup, n_bootstrap=n_bootstrap, seed=boot_seed)
    compute_harmonic_mean_bootstrap_and_pairs(fs_rows, manifest_lookup=manifest_lookup, n_bootstrap=n_bootstrap, seed=boot_seed + 111)
    if all_pairs_doc:
        _write_csv(out_dir / "pairwise_significance_docvqa.csv", all_pairs_doc)
    if all_pairs_tv:
        _write_csv(out_dir / "pairwise_significance_textvqa.csv", all_pairs_tv)
    if all_pairs_hm:
        _write_csv(out_dir / "pairwise_significance_hm.csv", all_pairs_hm)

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
        "cluster_permutation_enabled": bool(manifest_lookup),
        "textvqa_metric": "EvalAIAnswerProcessor + 10-way Leave-One-Out (Singh et al., 2019)",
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


def rescore_runs_vqa_accuracy(runs_root: Path, model: str) -> int:
    """
    Re-scores all stored `preds_{validation,test}_{docvqa,textvqa}.jsonl` files under `runs_root/model`
    with official EvalAI + LOO `compute_vqa_accuracy` and updates corresponding metrics JSON / run_card.yaml files.
    """
    import yaml

    model_root = runs_root / model
    if not model_root.exists():
        return 0
    updated_dirs = 0
    for pred_doc_p in sorted(model_root.rglob("preds_*.jsonl")):
        # Re-score every predictions file individually
        lines_out = []
        vqa_scores = []
        anls_scores = []
        for raw_line in pred_doc_p.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            pred = rec.get("prediction", "")
            ans = rec.get("answers", [])
            new_vqa = round(float(compute_vqa_accuracy(pred, ans)), 6)
            rec["vqa_accuracy"] = new_vqa
            vqa_scores.append(new_vqa)
            anls_scores.append(float(rec.get("anls", compute_anls(pred, ans))))
            lines_out.append(json.dumps(rec, ensure_ascii=False))
        pred_doc_p.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")

    # Recompute aggregate JSON / YAML metrics for every run directory containing predictions
    seen_dirs = {p.parent for p in model_root.rglob("preds_*.jsonl")}
    for rdir in sorted(seen_dirs):
        touched = False
        for split_name in ("validation", "test"):
            dp = rdir / f"preds_{split_name}_docvqa.jsonl"
            tp = rdir / f"preds_{split_name}_textvqa.jsonl"
            if not (dp.exists() and tp.exists()):
                continue
            _, d_anls, d_vqa = load_jsonl_scores(dp)
            _, t_anls, t_vqa = load_jsonl_scores(tp)
            doc_anls_m = round(float(d_anls.mean()), 6)
            doc_vqa_m = round(float(d_vqa.mean()), 6)
            tv_anls_m = round(float(t_anls.mean()), 6)
            tv_vqa_m = round(float(t_vqa.mean()), 6)
            hm_m = round((2.0 * doc_anls_m * tv_vqa_m) / max(doc_anls_m + tv_vqa_m, 1e-8), 6)

            if split_name == "validation":
                vp = rdir / "val_metrics.json"
                if vp.exists():
                    vdata = json.loads(vp.read_text(encoding="utf-8"))
                    if isinstance(vdata.get("splits"), dict) and "validation" in vdata["splits"]:
                        vdata["splits"]["validation"].update({
                            "docvqa_anls": doc_anls_m,
                            "docvqa_vqa_accuracy": doc_vqa_m,
                            "textvqa_anls": tv_anls_m,
                            "textvqa_vqa_accuracy": tv_vqa_m,
                            "harmonic_mean": hm_m,
                        })
                    else:
                        old_tv = vdata.get("textvqa_vqa_accuracy")
                        old_hm = vdata.get("harmonic_mean")
                        old_sel = vdata.get("selection_score")
                        vdata["docvqa_anls"] = doc_anls_m
                        vdata["docvqa_vqa_accuracy"] = doc_vqa_m
                        vdata["textvqa_anls"] = tv_anls_m
                        vdata["textvqa_vqa_accuracy"] = tv_vqa_m
                        vdata["harmonic_mean"] = hm_m
                        if old_sel is not None:
                            if old_tv is not None and abs(float(old_sel) - float(old_tv)) < 1e-5:
                                vdata["selection_score"] = tv_vqa_m
                            elif old_hm is not None and abs(float(old_sel) - float(old_hm)) < 1e-5:
                                vdata["selection_score"] = hm_m
                    vp.write_text(json.dumps(vdata, indent=2), encoding="utf-8")
                    touched = True

                rc = rdir / "run_card.yaml"
                if rc.exists():
                    rc_data = yaml.safe_load(rc.read_text(encoding="utf-8")) or {}
                    ev = rc_data.get("evaluation_results")
                    if isinstance(ev, dict):
                        if isinstance(ev.get("splits"), dict) and "validation" in ev["splits"]:
                            ev["splits"]["validation"].update({
                                "docvqa_anls": doc_anls_m,
                                "docvqa_vqa_accuracy": doc_vqa_m,
                                "textvqa_anls": tv_anls_m,
                                "textvqa_vqa_accuracy": tv_vqa_m,
                                "harmonic_mean": hm_m,
                            })
                        elif "textvqa_vqa_accuracy" in ev:
                            old_tv = ev.get("textvqa_vqa_accuracy")
                            old_hm = ev.get("harmonic_mean")
                            old_sel = ev.get("selection_score")
                            ev["docvqa_anls"] = doc_anls_m
                            ev["docvqa_vqa_accuracy"] = doc_vqa_m
                            ev["textvqa_anls"] = tv_anls_m
                            ev["textvqa_vqa_accuracy"] = tv_vqa_m
                            ev["harmonic_mean"] = hm_m
                            if old_sel is not None:
                                if old_tv is not None and abs(float(old_sel) - float(old_tv)) < 1e-5:
                                    ev["selection_score"] = tv_vqa_m
                                elif old_hm is not None and abs(float(old_sel) - float(old_hm)) < 1e-5:
                                    ev["selection_score"] = hm_m
                        rc.write_text(yaml.safe_dump(rc_data, sort_keys=False), encoding="utf-8")
            else:
                tp_json = rdir / "test_metrics.json"
                if tp_json.exists():
                    tdata = json.loads(tp_json.read_text(encoding="utf-8"))
                    if isinstance(tdata.get("metrics"), dict):
                        tdata["metrics"].update({
                            "docvqa_anls": doc_anls_m,
                            "docvqa_vqa_accuracy": doc_vqa_m,
                            "textvqa_anls": tv_anls_m,
                            "textvqa_vqa_accuracy": tv_vqa_m,
                            "harmonic_mean": hm_m,
                        })
                        tp_json.write_text(json.dumps(tdata, indent=2), encoding="utf-8")
                        touched = True
                # Also sync Z0 val_metrics.json/run_card.yaml if Z0 has splits.test
                if rdir.name == "Z0":
                    for fname, loader, dumper in [
                        ("val_metrics.json", lambda p: json.loads(p.read_text(encoding="utf-8")), lambda p, d: p.write_text(json.dumps(d, indent=2), encoding="utf-8")),
                        ("run_card.yaml", lambda p: yaml.safe_load(p.read_text(encoding="utf-8")), lambda p, d: p.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")),
                    ]:
                        zp = rdir / fname
                        if zp.exists():
                            zd = loader(zp)
                            node = zd.get("evaluation_results", zd) if fname == "run_card.yaml" else zd
                            if isinstance(node, dict) and isinstance(node.get("splits"), dict) and "test" in node["splits"]:
                                node["splits"]["test"].update({
                                    "docvqa_anls": doc_anls_m,
                                    "docvqa_vqa_accuracy": doc_vqa_m,
                                    "textvqa_anls": tv_anls_m,
                                    "textvqa_vqa_accuracy": tv_vqa_m,
                                    "harmonic_mean": hm_m,
                                })
                                dumper(zp, zd)
        if touched:
            updated_dirs += 1
    return updated_dirs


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
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    parser.add_argument("--n_permutations", type=int, default=5000)
    parser.add_argument("--boot_seed", type=int, default=42)
    parser.add_argument("--manifest_path", default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--rescore_vqa", action="store_true", help="Re-score saved predictions JSONL/metrics JSON/run_card.yaml with official EvalAI + LOO VQA accuracy before computing stats.")
    parser.add_argument("--out_dir", default=None, help="Output directory (defaults to EVALUATION/ALT_THREE_SPLITS/results/{eval_split}).")
    args = parser.parse_args()

    if args.rescore_vqa:
        n_upd = rescore_runs_vqa_accuracy(Path(args.runs_root), args.model)
        print(f"Re-scored Official EvalAI + LOO VQA Accuracy across {n_upd} run directories under {args.runs_root}/{args.model}.")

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
