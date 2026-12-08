"""
Metrics bridge (ANLS & VQA Accuracy) and curated example / benchmark JSON loaders.
Uses TRAIN.src.metrics when available inside the monorepo, with a standalone fallback.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .settings import resolve_rel_path

try:
    from TRAIN.src.metrics import compute_anls, compute_vqa_accuracy
except Exception:

    def _normalize_answer(s: str) -> str:
        if s is None:
            return ""
        return re.sub(r"\s+", " ", str(s).lower().strip())

    def _levenshtein(s1: str, s2: str) -> int:
        if len(s1) < len(s2):
            return _levenshtein(s2, s1)
        if not s2:
            return len(s1)
        prev = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr = [i + 1]
            for j, c2 in enumerate(s2):
                curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
            prev = curr
        return prev[-1]

    def compute_anls(prediction: str, ground_truths: List[str], threshold: float = 0.5) -> float:
        pred_clean = _normalize_answer(prediction)
        if not ground_truths:
            return 0.0
        max_sim = 0.0
        for gt in ground_truths:
            gt_clean = _normalize_answer(gt)
            if not pred_clean and not gt_clean:
                sim = 1.0
            elif not pred_clean or not gt_clean:
                sim = 0.0
            else:
                nld = _levenshtein(pred_clean, gt_clean) / max(len(pred_clean), len(gt_clean))
                sim = (1.0 - nld) if nld < threshold else 0.0
            if sim > max_sim:
                max_sim = sim
        return max_sim

    def compute_vqa_accuracy(prediction: str, ground_truths: List[str]) -> float:
        pred_clean = _normalize_answer(prediction)
        if not ground_truths:
            return 0.0
        matches = sum(1 for gt in ground_truths if pred_clean == _normalize_answer(gt))
        return min(matches / 3.0, 1.0)


def score_prediction(prediction: str, ground_truths: Optional[List[str]]) -> Optional[Dict[str, float]]:
    """Computes live ANLS & VQA-Accuracy percentages when ground-truth answers are supplied."""
    if not ground_truths:
        return None
    cleaned = [str(g).strip() for g in ground_truths if str(g).strip()]
    if not cleaned:
        return None
    return {
        "anls": round(compute_anls(prediction, cleaned) * 100.0, 2),
        "vqa_accuracy": round(compute_vqa_accuracy(prediction, cleaned) * 100.0, 2),
    }


def load_examples_manifest(
    project_root: Path,
    examples_dir: Path,
    manifest_path: Path,
) -> List[Dict[str, Any]]:
    """
    Loads curated examples from manifest.json (if present) or raw image files placed
    directly inside DEMO/assets/examples/. Returns an empty list when empty by default.
    """
    entries: List[Dict[str, Any]] = []
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_items = payload.get("examples", payload) if isinstance(payload, dict) else payload
        for item in raw_items or []:
            img_rel = item.get("image_path")
            if not img_rel:
                continue
            resolved = resolve_rel_path(project_root, str(img_rel))
            if not resolved.is_file():
                resolved = examples_dir / Path(str(img_rel)).name
            if resolved.is_file():
                entries.append(
                    {
                        "id": str(item.get("id", resolved.stem)),
                        "domain": str(item.get("domain", "unknown")),
                        "question": str(item.get("question", "")),
                        "answers": list(item.get("answers") or []),
                        "image_path": str(resolved),
                        "note": str(item.get("note", "")),
                    }
                )
        return entries

    # Support dropping arbitrary image files directly into DEMO/assets/examples/
    if examples_dir.is_dir():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            for img_path in sorted(examples_dir.rglob(ext)):
                entries.append(
                    {
                        "id": img_path.stem,
                        "domain": img_path.parent.name if img_path.parent != examples_dir else "custom",
                        "question": "",
                        "answers": [],
                        "image_path": str(img_path),
                        "note": "",
                    }
                )
    return entries


def load_benchmark_summary(results_json_path: Path) -> Optional[Dict[str, Any]]:
    """Loads CROSSVQA_RESULTS_TO_DATE.json safely when present."""
    if not results_json_path.is_file():
        return None
    return json.loads(results_json_path.read_text(encoding="utf-8"))


FIGURE_CAPTIONS = {
    "fig_baseline_grouped_bars.png": "Main Matrix: DocVQA ANLS, TextVQA VQA-Accuracy & Harmonic Mean (95% Bootstrap CI)",
    "fig_pareto_tradeoff.png": "Pareto Frontier: Source Retention vs. Target Adaptation",
    "fig_transfer_vs_forgetting.png": "Transfer Gain (TG vs B1) vs. Catastrophic Forgetting (FR vs B2)",
    "fig_few_shot_learning_curve.png": "Few-Shot Target Scaling Curve (B1 vs B4 across 1%–100% TextVQA)",
    "fig_subgroup_breakdown.png": "Subgroup Slice Breakdown (OCR Density & Question Type)",
    "fig_training_dynamics.png": "Training Loss & Validation Convergence Dynamics",
    "fig_error_taxonomy_B4.png": "B4 Error Taxonomy Preview (E1–E7)",
}


def extract_benchmark_tables(summary: Dict[str, Any]) -> Tuple[str, List[List[Any]], List[List[Any]]]:
    """Formats Phase A domain gap and held-out NEW_test tables from CROSSVQA_RESULTS_TO_DATE.json."""
    gap = summary.get("zero_shot_domain_gap") or {}
    gap_md = (
        "### Phase A8/A9 Zero-Shot Latent Domain Gap (`SmolVLM-500M-Base`)\n"
        f"- **Deduplicated Sample Pairs:** `n_doc = {gap.get('n_doc', 794)}`, `n_scene = {gap.get('n_scene', 794)}`\n"
        f"- **RKHS MMD:** `{gap.get('rkhs_mmd', 0.0):.6f}`\n"
        f"- **5-Fold Linear Probe Accuracy:** `{gap.get('accuracy', 0.0) * 100:.2f}%` "
        f"(error rate `{gap.get('error_rate', 0.0):.6f}`)\n"
        f"- **Proxy A-Distance (d_A):** `{gap.get('proxy_a_distance', 0.0):.6f}` (near theoretical ceiling `2.0`, confirming Hypothesis **H1**)"
    )

    test_eval = (summary.get("evaluation") or {}).get("test") or {}

    def _fmt_ci(block: Dict[str, Any]) -> str:
        if not block:
            return "—"
        return f"{block['mean']*100:.2f} [{block['ci_low']*100:.2f}, {block['ci_high']*100:.2f}]"

    def _fmt_delta(block: Dict[str, Any]) -> str:
        if not block:
            return "—"
        return f"{block['delta']*100:+.2f}% (p={block['p_value']:.4f})"

    main_rows: List[List[Any]] = []
    for row in test_eval.get("main_results") or []:
        main_rows.append(
            [
                row.get("label"),
                _fmt_ci(row.get("docvqa_anls") or {}),
                _fmt_ci(row.get("textvqa_vqa_accuracy") or {}),
                round(float(row.get("harmonic_mean", 0.0)) * 100, 2),
                _fmt_delta(row.get("tg_vs_b1") or {}),
                _fmt_delta(row.get("fr_vs_b2") or {}),
            ]
        )

    few_rows: List[List[Any]] = []
    for row in test_eval.get("few_shot_results") or []:
        few_rows.append(
            [
                row.get("label"),
                f"{row.get('few_shot_pct', 100)}%",
                _fmt_ci(row.get("docvqa_anls") or {}),
                _fmt_ci(row.get("textvqa_vqa_accuracy") or {}),
                round(float(row.get("harmonic_mean", 0.0)) * 100, 2),
                _fmt_delta(row.get("tg_vs_b1") or {}),
                _fmt_delta(row.get("fr_vs_b2") or {}),
            ]
        )

    return gap_md, main_rows, few_rows


def collect_test_figures(figures_dir: Path) -> List[Tuple[str, str]]:
    """Collects held-out test figure paths with captions."""
    if not figures_dir.is_dir():
        return []
    items: List[Tuple[str, str]] = []
    for img_path in sorted(figures_dir.glob("*.png")):
        caption = FIGURE_CAPTIONS.get(img_path.name, img_path.stem.replace("_", " ").title())
        items.append((str(img_path), caption))
    return items
