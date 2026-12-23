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
    from TRAIN.src.metrics import compute_anls, compute_vqa_accuracy, normalize_vqa_answer
except Exception:
    _VQA_CONTRACTIONS = {
        "aint": "ain't", "arent": "aren't", "cant": "can't", "couldve": "could've",
        "couldnt": "couldn't", "couldn'tve": "couldn't've", "couldnt've": "couldn't've",
        "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't",
        "hadnt've": "hadn't've", "hadn'tve": "hadn't've", "hasnt": "hasn't", "havent": "haven't",
        "hed": "he'd", "hed've": "he'd've", "he'dve": "he'd've", "hes": "he's", "howd": "how'd",
        "howll": "how'll", "hows": "how's", "Id've": "I'd've", "I'dve": "I'd've", "Im": "I'm",
        "Ive": "I've", "isnt": "isn't", "itd": "it'd", "itd've": "it'd've", "it'dve": "it'd've",
        "its": "it's", "lets": "let's", "maam": "ma'am", "mightnt": "mightn't",
        "mightnt've": "mightn't've", "mightn'tve": "mightn't've", "mightve": "might've",
        "mustnt": "mustn't", "mustve": "must've", "neednt": "needn't", "notve": "not've",
        "oclock": "o'clock", "oughtnt": "oughtn't", "ow's'at": "'ow's'at", "'ows'at": "'ow's'at",
        "'ow'sat": "'ow's'at", "shant": "shan't", "shed've": "she'd've", "she'dve": "she'd've",
        "she's": "she's", "shouldve": "should've", "shouldnt": "shouldn't",
        "shouldnt've": "shouldn't've", "shouldn'tve": "shouldn't've", "somebody'd": "somebodyd",
        "somebodyd've": "somebody'd've", "somebody'dve": "somebody'd've", "somebodyll": "somebody'll",
        "somebodys": "somebody's", "someoned": "someone'd", "someoned've": "someone'd've",
        "someone'dve": "someone'd've", "someonell": "someone'll", "someones": "someone's",
        "somethingd": "something'd", "somethingd've": "something'd've", "something'dve": "something'd've",
        "somethingll": "something'll", "thats": "that's", "thered": "there'd",
        "thered've": "there'd've", "there'dve": "there'd've", "therere": "there're",
        "theres": "there's", "theyd": "they'd", "theyd've": "they'd've", "they'dve": "they'd've",
        "theyll": "they'll", "theyre": "they're", "theyve": "they've", "twas": "'twas",
        "wasnt": "wasn't", "wed've": "we'd've", "we'dve": "we'd've", "weve": "we've",
        "werent": "weren't", "whatll": "what'll", "whatre": "what're", "whats": "what's",
        "whatve": "what've", "whens": "when's", "whered": "where'd", "wheres": "where's",
        "whereve": "where've", "whod": "who'd", "whod've": "who'd've", "who'dve": "who'd've",
        "wholl": "who'll", "whos": "who's", "whove": "who've", "whyll": "why'll",
        "whyre": "why're", "whys": "why's", "wont": "won't", "wouldve": "would've",
        "wouldnt": "wouldn't", "wouldnt've": "wouldn't've", "wouldn'tve": "wouldn't've",
        "yall": "y'all", "yall'll": "y'all'll", "y'allll": "y'all'll", "yall'd've": "y'all'd've",
        "y'alld've": "y'all'd've", "y'all'dve": "y'all'd've", "youd": "you'd",
        "youd've": "you'd've", "you'dve": "you'd've", "youll": "you'll", "youre": "you're",
        "youve": "you've",
    }
    _VQA_MANUAL_MAP = {
        "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
        "nine": "9", "ten": "10",
    }
    _VQA_ARTICLES = {"a", "an", "the"}
    _VQA_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
    _VQA_COMMA_STRIP = re.compile(r"(\d)(\,)(\d)")
    _VQA_PUNCT = [
        ";", r"/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-",
        ">", "<", "@", "`", ",", "?", "!",
    ]

    def _normalize_answer(s: str) -> str:
        if s is None:
            return ""
        return re.sub(r"\s+", " ", str(s).lower().strip())

    def normalize_vqa_answer(s: str) -> str:
        if s is None:
            return ""
        text = str(s).replace("\n", " ").replace("\t", " ").strip()
        out = text
        has_comma_in_num = _VQA_COMMA_STRIP.search(text) is not None
        for p in _VQA_PUNCT:
            if (p + " " in text or " " + p in text) or has_comma_in_num:
                out = out.replace(p, "")
            else:
                out = out.replace(p, " ")
        out = _VQA_PERIOD_STRIP.sub("", out)
        words = []
        for w in out.lower().split():
            w = _VQA_MANUAL_MAP.get(w, w)
            if w not in _VQA_ARTICLES:
                w = _VQA_CONTRACTIONS.get(w, w)
                words.append(w)
        return " ".join(words)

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

    def compute_vqa_accuracy(prediction: str, ground_truths: List[str], leave_one_out: Optional[bool] = None) -> float:
        if not ground_truths:
            return 0.0
        pred_clean = normalize_vqa_answer(prediction)
        gt_clean = [normalize_vqa_answer(gt) for gt in ground_truths]
        total = len(gt_clean)
        use_loo = (total >= 4) if leave_one_out is None else bool(leave_one_out)
        matches = sum(1 for gt in gt_clean if gt == pred_clean)
        if not use_loo or total < 2:
            return min(matches / 3.0, 1.0)
        return sum(min((matches - (1 if gt == pred_clean else 0)) / 3.0, 1.0) for gt in gt_clean) / total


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
    "fig_error_taxonomy_B4.png": "B4 Error Taxonomy — 200/200 Visually Verified (E1–E7)",
}


def extract_benchmark_tables(summary: Dict[str, Any]) -> Tuple[str, List[List[Any]], List[List[Any]]]:
    """Formats Phase A domain gap and held-out NEW_test tables from CROSSVQA_RESULTS_TO_DATE.json."""
    gap = summary.get("zero_shot_domain_gap") or {}
    grp_line = ""
    if "group_proxy_a_distance" in gap:
        grp_line = (
            f"\n- **5-Fold Parent-Doc `StratifiedGroupKFold` (`ucsf_document_id` G={gap.get('n_doc_groups', 421)}):** "
            f"Accuracy `{gap.get('group_accuracy', 0.0) * 100:.2f}%`, "
            f"error rate `{gap.get('group_error_rate', 0.0):.6f}`, "
            f"**Group $d_A$ = `{gap.get('group_proxy_a_distance', 0.0):.6f}`**"
        )
    gap_md = (
        "### Phase A8/A9 Zero-Shot Latent Domain Gap (`SmolVLM-500M-Base`)\n"
        f"- **Deduplicated Sample Pairs:** `n_doc = {gap.get('n_doc', 794)}`, `n_scene = {gap.get('n_scene', 794)}`\n"
        f"- **RKHS MMD:** `{gap.get('rkhs_mmd', 0.0):.6f}`\n"
        f"- **5-Fold `StratifiedKFold` Linear Probe:** `{gap.get('accuracy', 0.0) * 100:.2f}%` "
        f"(error rate `{gap.get('error_rate', 0.0):.6f}`), **Proxy A-Distance ($d_A$):** `{gap.get('proxy_a_distance', 0.0):.6f}`"
        f"{grp_line}"
    )

    test_eval = (summary.get("evaluation") or {}).get("test") or {}

    def _fmt_ci(block: Dict[str, Any]) -> str:
        if not block:
            return "—"
        lo = block.get("cluster_ci_low", block["ci_low"])
        hi = block.get("cluster_ci_high", block["ci_high"])
        return f"{block['mean']*100:.2f} [{lo*100:.2f}, {hi*100:.2f}]"

    def _fmt_hm(row: Dict[str, Any]) -> Any:
        hm_ci = row.get("harmonic_mean_ci")
        if hm_ci:
            return _fmt_ci(hm_ci)
        return round(float(row.get("harmonic_mean", 0.0)) * 100, 2)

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
                _fmt_hm(row),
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
                _fmt_hm(row),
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
