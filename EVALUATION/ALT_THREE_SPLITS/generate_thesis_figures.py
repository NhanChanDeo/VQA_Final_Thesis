"""
Publication-Grade 300-dpi Thesis Figure Generator for CrossVQA (ALT_THREE_SPLITS).

Consumes `EVALUATION/ALT_THREE_SPLITS/results/{eval_split}/statistical_summary.json`
plus `train_log.jsonl` / `run_card.yaml` and generates:
  1. fig_baseline_grouped_bars.png   (DocVQA ANLS, TextVQA VQA-Acc, Harmonic Mean + 95% CI)
  2. fig_pareto_tradeoff.png         (DocVQA ANLS vs TextVQA VQA-Acc with iso-Harmonic-Mean curves)
  3. fig_transfer_vs_forgetting.png  (Transfer Gain vs Forgetting Rate quadrant)
  4. fig_training_dynamics.png       (Rolling training loss & Peak VRAM / Runtime)
  5. fig_few_shot_learning_curve.png (If few_shot_results exist)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

_EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = _EVAL_DIR.parents[1]
for _p in (str(REPO_ROOT), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _eval_common import parse_exp_aliases, resolve_run_with_fallback  # noqa: E402

EXP_COLORS = {
    "Z0": "#7f7f7f",
    "B1": "#0072B2",
    "B2": "#E69F00",
    "B3": "#CC79A7",
    "B3_2ep": "#AA4499",
    "B4": "#009E73",
    "B5": "#D55E00",
    "B6": "#332288",
    "B6_soft": "#88CCEE",
    "M1": "#117733",
    "M1_hard": "#44AA99",
    "M2": "#8C564B",
    "M3": "#1F77B4",
}


def _primary_half_width(stat: Dict[str, float]) -> float:
    return float(stat.get("cluster_half_width", stat.get("half_width", 0.0)))


def plot_grouped_bars(main_results: List[Dict[str, Any]], out_path: Path, model: str, eval_split: str) -> None:
    labels = [r["label"] for r in main_results]
    doc_m = [100.0 * r["docvqa_anls"]["mean"] for r in main_results]
    doc_hw = [100.0 * _primary_half_width(r["docvqa_anls"]) for r in main_results]
    tv_m = [100.0 * r["textvqa_vqa_accuracy"]["mean"] for r in main_results]
    tv_hw = [100.0 * _primary_half_width(r["textvqa_vqa_accuracy"]) for r in main_results]
    hm_m = [100.0 * r["harmonic_mean"] for r in main_results]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(max(10.5, 1.35 * len(labels)), 5.2), dpi=300)

    b1 = ax.bar(x - w, doc_m, width=w, yerr=doc_hw, capsize=3, label="DocVQA ANLS (%)", color="#0072B2")
    b2 = ax.bar(x, tv_m, width=w, yerr=tv_hw, capsize=3, label="TextVQA VQA-Acc (%)", color="#E69F00")
    b3 = ax.bar(x + w, hm_m, width=w, label="Harmonic Mean (%)", color="#009E73")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Score (%) with 95% Cluster Bootstrap CI", fontsize=10.5)
    ax.set_ylim(0, 88)
    ax.set_title(f"CrossVQA Performance Comparison ({model}, split={eval_split})", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_pareto_tradeoff(main_results: List[Dict[str, Any]], out_path: Path, model: str, eval_split: str) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=300)

    # Iso-Harmonic-Mean curves
    gx = np.linspace(5.0, 85.0, 200)
    for hm_pct in (20, 30, 40, 50, 60, 70):
        denom = 2.0 * gx - hm_pct
        valid = denom > 1.0
        gy = np.where(valid, (hm_pct * gx) / np.maximum(denom, 1e-6), np.nan)
        gy = np.where((gy >= 0) & (gy <= 85), gy, np.nan)
        ax.plot(gx, gy, linestyle="--", linewidth=0.9, color="#b0b0b0", alpha=0.7)
        # Label curve near upper-right edge
        idx = np.nanargmin(np.abs(gx - 78.0))
        if np.isfinite(gy[idx]):
            ax.text(78.5, gy[idx], f"HM={hm_pct}%", fontsize=7.5, color="#777777", va="center")

    pts = []
    for r in main_results:
        xv = 100.0 * r["docvqa_anls"]["mean"]
        xhw = 100.0 * _primary_half_width(r["docvqa_anls"])
        yv = 100.0 * r["textvqa_vqa_accuracy"]["mean"]
        yhw = 100.0 * _primary_half_width(r["textvqa_vqa_accuracy"])
        col = EXP_COLORS.get(r["exp"], "#333333")
        ax.errorbar(xv, yv, xerr=xhw, yerr=yhw, fmt="o", markersize=8.5, capsize=3, color=col, elinewidth=1.3, label=f"{r['label']} (HM={100*r['harmonic_mean']:.2f}%)")
        ax.annotate(r["label"], (xv, yv), xytext=(6, 5), textcoords="offset points", fontsize=9.5, fontweight="bold", color=col)
        pts.append((xv, yv))

    # Pareto frontier (non-dominated points maximizing both x and y)
    pareto = [
        p for p in pts
        if not any((q[0] >= p[0] and q[1] >= p[1] and (q[0] > p[0] or q[1] > p[1])) for q in pts)
    ]
    pareto.sort(key=lambda t: t[0])
    if len(pareto) >= 2:
        ax.plot([p[0] for p in pareto], [p[1] for p in pareto], linestyle="-", linewidth=1.6, color="#222222", alpha=0.7, label="Pareto Frontier")

    ax.set_xlim(-2, 85)
    ax.set_ylim(0, 75)
    ax.set_xlabel("DocVQA ANLS (%)", fontsize=10.5)
    ax.set_ylabel("TextVQA VQA-Accuracy (%)", fontsize=10.5)
    ax.set_title(f"Domain Trade-off & Pareto Frontier ({model}, split={eval_split})", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_transfer_vs_forgetting(main_results: List[Dict[str, Any]], out_path: Path, model: str, eval_split: str) -> None:
    pts = [r for r in main_results if "tg_vs_b1" in r and "fr_vs_b2" in r]
    if not pts:
        return

    fig, ax = plt.subplots(figsize=(7.6, 5.8), dpi=300)
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.1)
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.1)
    ax.axhspan(0, 12, xmin=0.0, xmax=0.5, facecolor="#e8f6ef", alpha=0.35)

    xs_all, ys_all = [], []
    for r in pts:
        fr_pct = 100.0 * r["fr_vs_b2"]["fr_point"]
        tg_pct = 100.0 * r["tg_vs_b1"]["tg_point"]
        xs_all.append(fr_pct)
        ys_all.append(tg_pct)
        col = EXP_COLORS.get(r["exp"], "#333333")
        ax.scatter(fr_pct, tg_pct, s=110, color=col, zorder=4)
        p_tg = r["tg_vs_b1"]["p_value"]
        p_fr = r["fr_vs_b2"]["p_value"]
        ax.annotate(
            f"{r['label']}\n(TG={tg_pct:+.2f}%, FR={fr_pct:+.2f}%)\np_TG={p_tg:.4f}, p_FR={p_fr:.4f}",
            (fr_pct, tg_pct),
            xytext=(8, -6),
            textcoords="offset points",
            fontsize=8.0,
            color=col,
            fontweight="bold",
        )

    ax.invert_xaxis()  # Left = higher forgetting; Right (FR <= 0) = retention / backward transfer
    ax.set_xlabel("Forgetting Rate on DocVQA vs. B2 (%)  [Lower / Negative is Better →]", fontsize=10)
    ax.set_ylabel("Transfer Gain on TextVQA vs. B1 (%)  [Higher is Better ↑]", fontsize=10)
    ax.set_title(f"Transfer Gain vs. Forgetting Rate Quadrant ({model}, split={eval_split})", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_training_dynamics(
    runs_root: Path,
    model: str,
    namespace: str,
    seed: int,
    exps: Sequence[str],
    aliases: Dict[str, str],
    fallback_namespaces: Sequence[str],
    out_path: Path,
) -> None:
    traces = []
    hw_stats = []
    for exp in exps:
        if exp == "Z0":
            continue
        res = resolve_run_with_fallback(
            runs_root=runs_root,
            model=model,
            namespace=namespace,
            exp=exp,
            seed=seed,
            few_shot_pct=100,
            eval_split=None,
            aliases=aliases,
            fallback_namespaces=fallback_namespaces,
            require_files=["train_log.jsonl"],
        )
        run_dir: Optional[Path] = res["run_dir"]
        if run_dir is None:
            continue
        losses = []
        peak_mem = 0.0
        for line in (run_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("loss_total") is not None:
                losses.append(float(rec["loss_total"]))
            if rec.get("gpu_mem_gb") is not None:
                peak_mem = max(peak_mem, float(rec["gpu_mem_gb"]))
        if losses:
            arr = np.asarray(losses, dtype=np.float64)
            win = max(min(len(arr) // 25, 30), 5)
            kernel = np.ones(win) / win
            smooth = np.convolve(arr, kernel, mode="valid")
            prog = np.linspace(0, 100, len(smooth))
            traces.append((exp, prog, smooth))

        card_p = run_dir / "run_card.yaml"
        gpu_prof, elapsed_hr = "unknown", 0.0
        if card_p.exists():
            card = yaml.safe_load(card_p.read_text(encoding="utf-8")) or {}
            tr = card.get("training", {}) or {}
            gpu_prof = str(tr.get("hardware_profile", "unknown"))
            if tr.get("elapsed_sec") is not None:
                elapsed_hr = float(tr["elapsed_sec"]) / 3600.0
        hw_stats.append((exp, gpu_prof, peak_mem, elapsed_hr))

    if not traces:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)
    for exp, prog, smooth in traces:
        ax1.plot(prog, smooth, label=exp, color=EXP_COLORS.get(exp, "#333333"), linewidth=1.7)
    ax1.set_xlabel("Training Progress (%)", fontsize=10)
    ax1.set_ylabel("Smoothed Training Loss (loss_total)", fontsize=10)
    ax1.set_title("Training Loss Convergence", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=9, frameon=True)

    if hw_stats:
        ex_labels = [f"{e}\n({g})" for e, g, _, _ in hw_stats]
        mems = [m for _, _, m, _ in hw_stats]
        hrs = [h for _, _, _, h in hw_stats]
        x = np.arange(len(ex_labels))
        w = 0.36
        ax2_r = ax2.twinx()
        ax2.bar(x - w / 2, mems, width=w, color="#0072B2", label="Peak VRAM (GB)")
        ax2_r.bar(x + w / 2, hrs, width=w, color="#E69F00", label="Elapsed Time (hr)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(ex_labels, fontsize=8.5)
        ax2.set_ylabel("Peak GPU Memory (GB)", fontsize=10, color="#0072B2")
        ax2_r.set_ylabel("Logged Elapsed Time (hr)", fontsize=10, color="#E69F00")
        ax2.set_title("Hardware Resource Footprint", fontsize=11, fontweight="bold")
        ax2.grid(axis="y", alpha=0.2)

    fig.suptitle(f"CrossVQA Training Dynamics & Cost ({model})", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_few_shot_curve(fs_results: List[Dict[str, Any]], out_path: Path, model: str, eval_split: str) -> None:
    pcts_all = sorted({int(r["few_shot_pct"]) for r in fs_results})
    if not fs_results or len(pcts_all) < 2:
        return
    exps = sorted({r["exp"] for r in fs_results})
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)

    for exp in exps:
        pts = sorted([r for r in fs_results if r["exp"] == exp], key=lambda d: d["few_shot_pct"])
        xs = [p["few_shot_pct"] for p in pts]
        ys = [100.0 * p["textvqa_vqa_accuracy"]["mean"] for p in pts]
        yerr = [100.0 * _primary_half_width(p["textvqa_vqa_accuracy"]) for p in pts]
        ax.errorbar(xs, ys, yerr=yerr, marker="o", capsize=3, linewidth=1.8, label=exp, color=EXP_COLORS.get(exp, "#333333"))

    ax.set_xscale("log")
    ax.set_xticks(pcts_all)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("TextVQA Training Subset (%)", fontsize=10.5)
    ax.set_ylabel("TextVQA VQA-Accuracy (%)", fontsize=10.5)
    ax.set_title(f"Few-Shot Target Adaptation Curve ({model}, split={eval_split})", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-dpi thesis figures from statistical_summary.json.")
    parser.add_argument("--runs_root", default="TRAIN/ALT_THREE_SPLITS/runs")
    parser.add_argument("--model", default="smolvlm_500m")
    parser.add_argument("--namespace", default="ebs64_v2")
    parser.add_argument("--fallback_namespaces", nargs="*", default=["ebs64", "default"])
    parser.add_argument("--exp_alias", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_split", default="validation", choices=["validation", "test"])
    parser.add_argument("--summary_json", default=None)
    parser.add_argument("--fig_dir", default=None)
    args = parser.parse_args()

    summary_path = Path(args.summary_json) if args.summary_json else Path(f"EVALUATION/ALT_THREE_SPLITS/results/{args.eval_split}/statistical_summary.json")
    fig_dir = Path(args.fig_dir) if args.fig_dir else Path(f"EVALUATION/ALT_THREE_SPLITS/figures/{args.eval_split}")
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    main_res = summary.get("main_results", [])
    fs_res = summary.get("few_shot_results", [])
    aliases = parse_exp_aliases(args.exp_alias)

    if main_res:
        plot_grouped_bars(main_res, fig_dir / "fig_baseline_grouped_bars.png", args.model, args.eval_split)
        plot_pareto_tradeoff(main_res, fig_dir / "fig_pareto_tradeoff.png", args.model, args.eval_split)
        plot_transfer_vs_forgetting(main_res, fig_dir / "fig_transfer_vs_forgetting.png", args.model, args.eval_split)

    plot_training_dynamics(
        runs_root=Path(args.runs_root),
        model=args.model,
        namespace=args.namespace,
        seed=args.seed,
        exps=[r["exp"] for r in main_res] or ["B1", "B2", "B3", "B4", "B5", "M1", "M2", "M3"],
        aliases=aliases,
        fallback_namespaces=args.fallback_namespaces,
        out_path=fig_dir / "fig_training_dynamics.png",
    )
    if fs_res:
        plot_few_shot_curve(fs_res, fig_dir / "fig_few_shot_learning_curve.png", args.model, args.eval_split)

    generated = sorted(p.name for p in fig_dir.glob("*.png"))
    print(f"[{args.eval_split}] Generated {len(generated)} figures in {fig_dir}: {generated}")


if __name__ == "__main__":
    main()
