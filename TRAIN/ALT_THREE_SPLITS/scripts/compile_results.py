"""
CPU-only results discovery, normalization, and compilation utilities for CrossVQA
(TRAIN/ALT_THREE_SPLITS/runs).

Discovers Z0, B1-B5, M1-M3, and few-shot runs across backbones and namespaces,
normalizes val/test/domain-gap schemas, computes Transfer Gain & Forgetting Rate,
and provides loaders for training logs, UMAP coordinates, and pairwise predictions.

Usage:
    python TRAIN/ALT_THREE_SPLITS/scripts/compile_results.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
import yaml

DEFAULT_ACTIVE_MODELS = ("smolvlm_500m",)
DEFAULT_EXCLUDE_NAMESPACES = ("ebs64",)
EXP_ORDER = ["Z0", "B1", "B2", "B3", "B3_2ep", "B4", "B5", "B6", "B6_soft", "M1", "M1_hard", "M2", "M3"]
EXP_RANK = {exp: idx for idx, exp in enumerate(EXP_ORDER)}

FOLDER_TO_EXP = {
    "Z0": "Z0",
    "B1_target_only": "B1",
    "B2_source_only": "B2",
    "B3_joint": "B3",
    "B4_seq_doc2text": "B4",
    "B5_seq_text2doc": "B5",
    "B6_ind_dual_soft": "B6_soft",
    "B6_ind_dual_hard": "B6",
    "M1_dual_lora_hard": "M1_hard",
    "M1_dual_lora": "M1",
    "M2_dual_lora_align": "M2",
    "M3_curriculum": "M3",
}

METRIC_COLS = [
    "docvqa_anls",
    "docvqa_vqa_accuracy",
    "textvqa_anls",
    "textvqa_vqa_accuracy",
    "harmonic_mean",
    "selection_score",
]


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Finds repository root containing TRAIN/src/__init__.py without importing torch."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "TRAIN" / "src" / "__init__.py").exists():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
    raise RuntimeError("Could not locate repository root containing TRAIN/src/__init__.py")


def _infer_exp_from_folder(folder_name: str) -> str:
    for prefix, exp in sorted(FOLDER_TO_EXP.items(), key=lambda kv: len(kv[0]), reverse=True):
        if folder_name == prefix or folder_name.startswith(f"{prefix}_"):
            return exp
    m = re.match(r"^(Z0|B[1-6]|M[1-3])(?:_|$)", folder_name)
    return m.group(1) if m else folder_name


def _parse_run_identity(rel_dir: Path, card: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts model, namespace, exp, seed, and few_shot_pct from path & run_card.yaml."""
    parts = rel_dir.parts
    model = parts[0] if parts else "unknown"
    tail = parts[1:]

    seed = 42
    few_shot_pct = 100
    namespace = "default"
    exp_folder = tail[-1] if tail else "unknown"

    if tail and re.match(r"^seed_(\d+)$", tail[-1]):
        seed = int(tail[-1].split("_", 1)[1])
        tail = tail[:-1]

    if tail:
        exp_folder = tail[-1]
        prefix_parts = tail[:-1]
        m_pct = re.search(r"_pct_(\d+)$", exp_folder)
        if m_pct:
            few_shot_pct = int(m_pct.group(1))
        if prefix_parts and prefix_parts[-1] == "few_shot":
            prefix_parts = prefix_parts[:-1]
        if prefix_parts:
            namespace = "/".join(prefix_parts)

    exp_cfg = card.get("experiment", {}) or {}
    data_cfg = card.get("data", {}) or {}
    model_cfg = card.get("model", {}) or {}
    train_cfg = card.get("training", {}) or {}

    exp = str(exp_cfg.get("exp") or _infer_exp_from_folder(exp_folder))
    seed = int(exp_cfg.get("seed", seed))
    few_shot_pct = int(data_cfg.get("few_shot_pct", few_shot_pct))
    if train_cfg.get("checkpoint_namespace"):
        namespace = str(train_cfg["checkpoint_namespace"])
    if namespace == "ebs64_v2_b3_2ep" and exp == "B3":
        exp = "B3_2ep"

    elapsed_sec = train_cfg.get("elapsed_sec")
    return {
        "model": model,
        "namespace": namespace,
        "exp": exp,
        "exp_folder": exp_folder,
        "seed": seed,
        "few_shot_pct": few_shot_pct,
        "include_ocr": bool(data_cfg.get("include_ocr", "_ocr" in exp_folder)),
        "backbone": model_cfg.get("backbone", model),
        "architecture_mode": model_cfg.get("architecture_mode", ""),
        "lora_r": model_cfg.get("lora_r"),
        "effective_batch_size": train_cfg.get("effective_batch_size"),
        "epochs": train_cfg.get("epochs"),
        "lr": train_cfg.get("lr"),
        "hardware_profile": train_cfg.get("hardware_profile", ""),
        "elapsed_sec": float(elapsed_sec) if elapsed_sec is not None else np.nan,
        "elapsed_hr": round(float(elapsed_sec) / 3600.0, 2) if elapsed_sec is not None else np.nan,
        "git_sha": exp_cfg.get("git_sha", ""),
        "run_id": exp_cfg.get("id", f"{exp}_{model}_seed{seed}"),
    }


def _summarize_train_log(log_path: Path) -> Dict[str, Any]:
    """Reads lightweight training log summary without expanding the full curve."""
    if not log_path.exists():
        return {
            "has_train_log": False,
            "log_steps": 0,
            "last_epoch": np.nan,
            "final_loss_total": np.nan,
            "min_loss_total": np.nan,
            "peak_gpu_mem_gb": np.nan,
        }
    steps = 0
    last_epoch = np.nan
    last_loss = np.nan
    min_loss = np.inf
    peak_mem = 0.0
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            steps += 1
            last_epoch = rec.get("epoch", last_epoch)
            loss = rec.get("loss_total")
            if loss is not None:
                last_loss = float(loss)
                min_loss = min(min_loss, last_loss)
            mem = rec.get("gpu_mem_gb")
            if mem is not None:
                peak_mem = max(peak_mem, float(mem))
    return {
        "has_train_log": True,
        "log_steps": steps,
        "last_epoch": last_epoch,
        "final_loss_total": round(last_loss, 4) if not np.isnan(last_loss) else np.nan,
        "min_loss_total": round(min_loss, 4) if np.isfinite(min_loss) else np.nan,
        "peak_gpu_mem_gb": round(peak_mem, 3) if peak_mem > 0 else np.nan,
    }


def _extract_split_metrics(metrics_path: Path, expected_split: str) -> Dict[str, Dict[str, float]]:
    """Normalizes both Z0 nested `splits` schema and B1-B5/M1-M3 flat metrics schema."""
    raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    if "splits" in raw and isinstance(raw["splits"], dict):
        return {
            sp: {k: float(vals[k]) for k in METRIC_COLS if k in vals and vals[k] is not None}
            for sp, vals in raw["splits"].items()
            if isinstance(vals, dict)
        }
    return {
        expected_split: {k: float(raw[k]) for k in METRIC_COLS if k in raw and raw[k] is not None}
    }


def discover_runs(
    runs_root: str | Path = "TRAIN/ALT_THREE_SPLITS/runs",
    repo_root: Optional[Path] = None,
    models: Optional[Sequence[str]] = DEFAULT_ACTIVE_MODELS,
    exclude_namespaces: Optional[Sequence[str]] = DEFAULT_EXCLUDE_NAMESPACES,
) -> pd.DataFrame:
    """
    Discovers all experiment runs under `runs_root` and returns a normalized tidy DataFrame
    with one row per (run_dir, split), enriched with Transfer Gain and Forgetting Rate.
    """
    root = repo_root or find_repo_root()
    runs_path = root / runs_root
    if not runs_path.exists():
        return pd.DataFrame()

    allowed_models = {str(m) for m in models} if models else None
    excluded_ns = {str(ns) for ns in exclude_namespaces} if exclude_namespaces else set()

    marker_names = ("val_metrics.json", "test_metrics.json", "run_card.yaml", "train_log.jsonl")
    run_dirs = sorted(
        {
            p.parent
            for name in marker_names
            for p in runs_path.rglob(name)
            if "_compiled" not in p.parts
        }
    )

    rows: List[Dict[str, Any]] = []
    for run_dir in run_dirs:
        rel_dir = run_dir.relative_to(runs_path)
        rel_repo = run_dir.relative_to(root).as_posix()

        card: Dict[str, Any] = {}
        card_path = run_dir / "run_card.yaml"
        if card_path.exists():
            card = yaml.safe_load(card_path.read_text(encoding="utf-8")) or {}

        ident = _parse_run_identity(rel_dir, card)
        if allowed_models is not None and ident["model"] not in allowed_models:
            continue
        if ident["namespace"] in excluded_ns:
            continue
        log_summary = _summarize_train_log(run_dir / "train_log.jsonl")

        split_payloads: Dict[str, Dict[str, float]] = {}
        for fname, default_sp in (("val_metrics.json", "validation"), ("test_metrics.json", "test")):
            mpath = run_dir / fname
            if mpath.exists():
                split_payloads.update(_extract_split_metrics(mpath, default_sp))

        if not split_payloads:
            row = {
                **ident,
                **log_summary,
                "split": "validation",
                "status": "incomplete_log_only",
                "has_preds_docvqa": (run_dir / "preds_validation_docvqa.jsonl").exists(),
                "has_preds_textvqa": (run_dir / "preds_validation_textvqa.jsonl").exists(),
                "run_rel_path": rel_repo,
                **{k: np.nan for k in METRIC_COLS},
            }
            rows.append(row)
            continue

        for sp, mvals in split_payloads.items():
            row = {
                **ident,
                **log_summary,
                "split": sp,
                "status": "complete",
                "has_preds_docvqa": (run_dir / f"preds_{sp}_docvqa.jsonl").exists(),
                "has_preds_textvqa": (run_dir / f"preds_{sp}_textvqa.jsonl").exists(),
                "run_rel_path": rel_repo,
                **{k: mvals.get(k, np.nan) for k in METRIC_COLS},
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = attach_transfer_forgetting(df)
    df["_exp_rank"] = df["exp"].map(lambda e: EXP_RANK.get(e, 99))
    df = (
        df.sort_values(
            ["model", "split", "namespace", "few_shot_pct", "_exp_rank", "seed"],
            ascending=[True, True, True, True, True, True],
        )
        .drop(columns=["_exp_rank"])
        .reset_index(drop=True)
    )
    return df


def compute_transfer_gain(score_model: float, score_b1: float) -> float:
    """Transfer Gain: TG = Score_Proposed - Score_TargetOnly."""
    return float(score_model) - float(score_b1)


def compute_forgetting_rate(anls_b2: float, anls_model: float) -> float:
    """Forgetting Rate: FR = ANLS_SourceOnly(Doc) - ANLS_Model(Doc)."""
    return float(anls_b2) - float(anls_model)


def paired_permutation_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_permutations: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired sign-flip permutation test on aligned sample-level scores (A - B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Aligned score arrays must be non-empty and equal length, got {len(a)} and {len(b)}.")

    diffs = a - b
    obs = float(diffs.mean())
    if np.allclose(diffs, 0.0):
        return {"delta": 0.0, "p_value": 1.0, "n": int(len(diffs))}

    rng = np.random.default_rng(int(seed))
    abs_obs = abs(obs) - 1e-12
    exceed = 0
    chunk = 500
    for start in range(0, int(n_permutations), chunk):
        cur = min(chunk, int(n_permutations) - start)
        signs = rng.choice((-1.0, 1.0), size=(cur, len(diffs)))
        perm_means = (signs * diffs).mean(axis=1)
        exceed += int(np.sum(np.abs(perm_means) >= abs_obs))

    p_val = (exceed + 1.0) / (float(n_permutations) + 1.0)
    return {"delta": round(obs, 6), "p_value": round(float(p_val), 6), "n": int(len(diffs))}


def attach_transfer_forgetting(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Transfer Gain (vs B1 TextVQA) and Forgetting Rate (vs B2 DocVQA)
    within each (model, namespace, split, seed, include_ocr) group.
    """
    out = df.copy()
    out["tg_textvqa_vs_b1"] = np.nan
    out["fr_docvqa_vs_b2"] = np.nan

    complete_mask = out["status"] == "complete"
    grp_cols = ["model", "namespace", "split", "seed", "include_ocr"]
    for _, grp in out[complete_mask].groupby(grp_cols, dropna=False):
        b1_rows = grp[(grp["exp"] == "B1") & (grp["few_shot_pct"] == 100)]
        b2_rows = grp[(grp["exp"] == "B2") & (grp["few_shot_pct"] == 100)]
        b1_score = float(b1_rows["textvqa_vqa_accuracy"].iloc[0]) if not b1_rows.empty else np.nan
        b2_score = float(b2_rows["docvqa_anls"].iloc[0]) if not b2_rows.empty else np.nan

        for idx, row in grp.iterrows():
            if not np.isnan(b1_score) and pd.notna(row["textvqa_vqa_accuracy"]):
                out.at[idx, "tg_textvqa_vs_b1"] = round(
                    compute_transfer_gain(float(row["textvqa_vqa_accuracy"]), b1_score), 6
                )
            if not np.isnan(b2_score) and pd.notna(row["docvqa_anls"]):
                out.at[idx, "fr_docvqa_vs_b2"] = round(
                    compute_forgetting_rate(b2_score, float(row["docvqa_anls"])), 6
                )
    return out


def load_train_logs(
    runs_df: pd.DataFrame,
    repo_root: Optional[Path] = None,
) -> pd.DataFrame:
    """Loads step-level metrics from train_log.jsonl for all runs that have logs."""
    root = repo_root or find_repo_root()
    if runs_df.empty:
        return pd.DataFrame()

    unique_runs = runs_df.drop_duplicates(subset=["run_rel_path"])
    frames: List[pd.DataFrame] = []
    for _, r in unique_runs.iterrows():
        log_path = root / str(r["run_rel_path"]) / "train_log.jsonl"
        if not log_path.exists():
            continue
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not records:
            continue
        sub = pd.DataFrame(records)
        total_steps = max(len(sub), 1)
        sub["progress_pct"] = (np.arange(1, len(sub) + 1) / total_steps) * 100.0
        sub["model"] = r["model"]
        sub["namespace"] = r["namespace"]
        sub["exp"] = r["exp"]
        sub["seed"] = r["seed"]
        sub["few_shot_pct"] = r["few_shot_pct"]
        sub["status"] = r["status"]
        sub["run_rel_path"] = r["run_rel_path"]
        sub["run_label"] = f"{r['model']} | {r['namespace']} | {r['exp']} (s{r['seed']})"
        frames.append(sub)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_domain_gap(
    runs_root: str | Path = "TRAIN/ALT_THREE_SPLITS/runs",
    repo_root: Optional[Path] = None,
    models: Optional[Sequence[str]] = DEFAULT_ACTIVE_MODELS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads Phase A8/A9 domain_gap_metrics.json and umap_coords.parquet across Z0 runs."""
    root = repo_root or find_repo_root()
    runs_path = root / runs_root
    if not runs_path.exists():
        return pd.DataFrame(), pd.DataFrame()

    allowed_models = {str(m) for m in models} if models else None
    metric_rows: List[Dict[str, Any]] = []
    umap_frames: List[pd.DataFrame] = []

    for dg_path in sorted(runs_path.rglob("domain_gap_metrics.json")):
        run_dir = dg_path.parent
        rel_parts = run_dir.relative_to(runs_path).parts
        model = rel_parts[0] if rel_parts else "unknown"
        if allowed_models is not None and model not in allowed_models:
            continue
        data = json.loads(dg_path.read_text(encoding="utf-8"))
        metric_rows.append(
            {
                "model": model,
                "exp_folder": rel_parts[-1] if rel_parts else "Z0",
                "run_rel_path": run_dir.relative_to(root).as_posix(),
                **data,
            }
        )
        umap_path = run_dir / "umap_coords.parquet"
        if umap_path.exists():
            udf = pl.read_parquet(umap_path).to_pandas()
            udf["model"] = model
            udf["exp_folder"] = rel_parts[-1] if rel_parts else "Z0"
            umap_frames.append(udf)

    dg_df = pd.DataFrame(metric_rows)
    umap_df = pd.concat(umap_frames, ignore_index=True) if umap_frames else pd.DataFrame()
    return dg_df, umap_df


def load_pairwise_predictions(
    run_rel_a: str,
    run_rel_b: str,
    split: str = "validation",
    domain: str = "docvqa",
    n_permutations: int = 2000,
    repo_root: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Loads and inner-joins per-sample predictions on `sample_id` for two runs,
    returning the aligned comparison DataFrame and paired permutation statistics.
    """
    root = repo_root or find_repo_root()
    path_a = root / run_rel_a / f"preds_{split}_{domain}.jsonl"
    path_b = root / run_rel_b / f"preds_{split}_{domain}.jsonl"
    if not path_a.exists() or not path_b.exists():
        missing = [str(p.relative_to(root)) for p in (path_a, path_b) if not p.exists()]
        raise FileNotFoundError(f"Missing prediction file(s): {', '.join(missing)}")

    score_col = "anls" if domain == "docvqa" else "vqa_accuracy"

    def _read_preds(p: Path) -> pd.DataFrame:
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        df_p = pd.DataFrame(recs)
        df_p["sample_id"] = df_p["sample_id"].astype(str)
        return df_p

    df_a = _read_preds(path_a)
    df_b = _read_preds(path_b)

    merged = df_a[["sample_id", "question", "answers", "prediction", "anls", "vqa_accuracy"]].merge(
        df_b[["sample_id", "prediction", "anls", "vqa_accuracy"]],
        on="sample_id",
        suffixes=("_a", "_b"),
    )
    merged["score_a"] = merged[f"{score_col}_a"].astype(float)
    merged["score_b"] = merged[f"{score_col}_b"].astype(float)
    merged["delta"] = merged["score_b"] - merged["score_a"]
    merged["answers_str"] = merged["answers"].apply(
        lambda xs: " | ".join(map(str, xs[:3])) if isinstance(xs, list) else str(xs)
    )

    perm = paired_permutation_test(
        merged["score_b"].to_numpy(),
        merged["score_a"].to_numpy(),
        n_permutations=n_permutations,
        seed=42,
    )
    summary = {
        "domain": domain,
        "split": split,
        "metric": score_col,
        "n_aligned": int(len(merged)),
        "mean_a": round(float(merged["score_a"].mean()), 6),
        "mean_b": round(float(merged["score_b"].mean()), 6),
        "delta_b_minus_a": round(float(merged["delta"].mean()), 6),
        "p_value": perm["p_value"],
        "wins_b": int((merged["delta"] > 1e-9).sum()),
        "ties": int((merged["delta"].abs() <= 1e-9).sum()),
        "wins_a": int((merged["delta"] < -1e-9).sum()),
    }
    return merged, summary


def _fmt_num(val: Any, digits: int = 4) -> str:
    if pd.isna(val):
        return "-"
    return f"{float(val):.{digits}f}"


def export_summary_csv(
    df: pd.DataFrame,
    out_path: str | Path = "TRAIN/ALT_THREE_SPLITS/runs/_compiled/compiled_summary.csv",
    repo_root: Optional[Path] = None,
) -> Path:
    """Writes the compiled summary DataFrame to CSV using a project-relative path."""
    root = repo_root or find_repo_root()
    target = root / out_path
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def export_summary_markdown(
    df: pd.DataFrame,
    domain_gap_df: Optional[pd.DataFrame] = None,
    out_path: str | Path = "TRAIN/ALT_THREE_SPLITS/runs/_compiled/compiled_summary.md",
    repo_root: Optional[Path] = None,
) -> Path:
    """Writes a formatted Markdown summary report (complete runs, incomplete runs, domain gap)."""
    root = repo_root or find_repo_root()
    target = root / out_path
    target.parent.mkdir(parents=True, exist_ok=True)

    lines: List[str] = ["# CrossVQA Compiled Training & Evaluation Results", ""]
    complete = df[df["status"] == "complete"].copy() if not df.empty else pd.DataFrame()
    incomplete = df[df["status"] != "complete"].copy() if not df.empty else pd.DataFrame()

    lines.append("## 1. Completed Runs")
    lines.append("")
    if complete.empty:
        lines.append("_No completed runs found._")
    else:
        headers = [
            "Model",
            "Namespace",
            "Split",
            "Exp",
            "Pct",
            "Seed",
            "DocVQA ANLS",
            "DocVQA VQA-Acc",
            "TextVQA ANLS",
            "TextVQA VQA-Acc",
            "Harmonic Mean",
            "TG (TextVQA vs B1)",
            "FR (DocVQA vs B2)",
            "Runtime (hr)",
        ]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["---"] * len(headers)) + "|")
        for _, r in complete.iterrows():
            vals = [
                str(r["model"]),
                str(r["namespace"]),
                str(r["split"]),
                str(r["exp"]),
                f"{int(r['few_shot_pct'])}%",
                str(int(r["seed"])),
                _fmt_num(r["docvqa_anls"]),
                _fmt_num(r["docvqa_vqa_accuracy"]),
                _fmt_num(r["textvqa_anls"]),
                _fmt_num(r["textvqa_vqa_accuracy"]),
                _fmt_num(r["harmonic_mean"]),
                _fmt_num(r["tg_textvqa_vs_b1"]),
                _fmt_num(r["fr_docvqa_vs_b2"]),
                _fmt_num(r["elapsed_hr"], digits=2),
            ]
            lines.append("| " + " | ".join(vals) + " |")
    lines.append("")

    if domain_gap_df is not None and not domain_gap_df.empty:
        lines.append("## 2. Domain Gap Diagnostics (Phase A8/A9)")
        lines.append("")
        dg_headers = ["Model", "n_doc", "n_scene", "RKHS MMD", "Proxy A-Distance", "Classifier Acc"]
        lines.append("| " + " | ".join(dg_headers) + " |")
        lines.append("|" + "|".join(["---"] * len(dg_headers)) + "|")
        for _, r in domain_gap_df.iterrows():
            vals = [
                str(r["model"]),
                str(int(r.get("n_doc", 0))),
                str(int(r.get("n_scene", 0))),
                _fmt_num(r.get("rkhs_mmd")),
                _fmt_num(r.get("proxy_a_distance")),
                _fmt_num(r.get("accuracy")),
            ]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    if not incomplete.empty:
        lines.append("## 3. Incomplete / Log-Only Runs")
        lines.append("")
        inc_headers = ["Model", "Namespace", "Exp", "Seed", "Log Steps", "Last Epoch", "Final Loss"]
        lines.append("| " + " | ".join(inc_headers) + " |")
        lines.append("|" + "|".join(["---"] * len(inc_headers)) + "|")
        for _, r in incomplete.iterrows():
            vals = [
                str(r["model"]),
                str(r["namespace"]),
                str(r["exp"]),
                str(int(r["seed"])),
                str(int(r.get("log_steps", 0))),
                _fmt_num(r.get("last_epoch"), digits=0),
                _fmt_num(r.get("final_loss_total")),
            ]
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile CrossVQA run metrics into CSV and Markdown.")
    parser.add_argument("--runs_root", default="TRAIN/ALT_THREE_SPLITS/runs")
    parser.add_argument("--out_dir", default="TRAIN/ALT_THREE_SPLITS/runs/_compiled")
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_ACTIVE_MODELS), help="Models to include (pass --models all to include all backbones).")
    parser.add_argument("--exclude_namespaces", nargs="*", default=list(DEFAULT_EXCLUDE_NAMESPACES))
    args = parser.parse_args()

    models_filter = None if (args.models and "all" in [m.lower() for m in args.models]) else args.models
    repo_root = find_repo_root()
    df = discover_runs(
        args.runs_root,
        repo_root=repo_root,
        models=models_filter,
        exclude_namespaces=args.exclude_namespaces,
    )
    dg_df, _ = load_domain_gap(args.runs_root, repo_root=repo_root, models=models_filter)

    out_dir = Path(args.out_dir)
    csv_path = export_summary_csv(df, out_dir / "compiled_summary.csv", repo_root=repo_root)
    md_path = export_summary_markdown(df, dg_df, out_dir / "compiled_summary.md", repo_root=repo_root)
    print(f"Discovered {len(df)} run rows ({int((df['status'] == 'complete').sum())} complete).")
    print(f"CSV exported to: {csv_path.relative_to(repo_root).as_posix()}")
    print(f"Markdown exported to: {md_path.relative_to(repo_root).as_posix()}")


if __name__ == "__main__":
    main()
