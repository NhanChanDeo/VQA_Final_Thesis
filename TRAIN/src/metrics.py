"""
Evaluation metrics implementation and run-card serialization for CrossVQA:
- ANLS (Average Normalized Levenshtein Similarity) for DocVQA
- VQA Accuracy (10-annotator soft consensus) for TextVQA
- Transfer Gain (TG) and Forgetting Rate (FR)
- JSONL prediction logger and standardized Run Card exporter
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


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
    """Standard lowercase and whitespace strip (used by DocVQA ANLS)."""
    if s is None:
        return ""
    s = str(s).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_vqa_answer(s: str) -> str:
    """Official EvalAIAnswerProcessor normalization for VQA v2 / TextVQA (Singh et al., 2019)."""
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


def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes basic edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def compute_anls(prediction: str, ground_truths: List[str], threshold: float = 0.5) -> float:
    """
    Computes ANLS (Average Normalized Levenshtein Similarity) for DocVQA.
    Formula: max_{a in GT} (1 - NL(pred, a)) if NL < threshold else 0.0
    """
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
            dist = levenshtein_distance(pred_clean, gt_clean)
            max_len = max(len(pred_clean), len(gt_clean))
            nld = dist / max_len
            sim = (1.0 - nld) if nld < threshold else 0.0
        if sim > max_sim:
            max_sim = sim
    return max_sim


def compute_vqa_accuracy(
    prediction: str,
    ground_truths: List[str],
    leave_one_out: Optional[bool] = None,
) -> float:
    """
    Computes official TextVQA / VQA v2 Accuracy using EvalAIAnswerProcessor normalization.
    Applies 10-annotator Leave-One-Out consensus (`mean_i min(#{j != i : norm(a_j) == norm(pred)} / 3.0, 1.0)`)
    when `leave_one_out=True` (default when `len(ground_truths) >= 4`), and `min(matches / 3.0, 1.0)`
    for <=3 user-entered references so Interactive Demo 1–3 string inputs behave consistently.
    """
    if not ground_truths:
        return 0.0
    pred_clean = normalize_vqa_answer(prediction)
    gt_clean = [normalize_vqa_answer(gt) for gt in ground_truths]
    total = len(gt_clean)
    use_loo = (total >= 4) if leave_one_out is None else bool(leave_one_out)

    matches = sum(1 for gt in gt_clean if gt == pred_clean)
    if not use_loo or total < 2:
        return min(matches / 3.0, 1.0)

    acc_sum = 0.0
    for gt in gt_clean:
        other_matches = matches - (1 if gt == pred_clean else 0)
        acc_sum += min(other_matches / 3.0, 1.0)
    return acc_sum / total


def evaluate_predictions(predictions: List[str], targets: List[List[str]], metric_type: str = "both") -> Dict[str, float]:
    """Evaluates a batch or dataset of predictions against ground-truth answer lists."""
    n = len(predictions)
    if n == 0:
        return {}

    results: Dict[str, float] = {}
    if metric_type in ["anls", "both"]:
        anls_scores = [compute_anls(p, g) for p, g in zip(predictions, targets)]
        results["anls"] = sum(anls_scores) / n

    if metric_type in ["vqa_accuracy", "both"]:
        vqa_scores = [compute_vqa_accuracy(p, g) for p, g in zip(predictions, targets)]
        results["vqa_accuracy"] = sum(vqa_scores) / n

    return results


def compute_transfer_gain(score_model: float, score_b1: float) -> float:
    """Transfer Gain: TG = Score_Proposed - Score_TargetOnly."""
    return float(score_model) - float(score_b1)


def compute_forgetting_rate(anls_b2: float, anls_model: float) -> float:
    """Forgetting Rate: FR = ANLS_SourceOnly(Doc) - ANLS_Model(Doc)."""
    return float(anls_b2) - float(anls_model)


def save_predictions_jsonl(records: List[Dict[str, Any]], output_path: str) -> None:
    """Writes per-sample predictions enriched with per-sample ANLS and VQA Accuracy."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            pred = rec.get("prediction", "")
            answers = rec.get("answers", [])
            enriched = dict(rec)
            enriched["anls"] = compute_anls(pred, answers)
            enriched["vqa_accuracy"] = compute_vqa_accuracy(pred, answers)
            f.write(json.dumps(enriched, ensure_ascii=False) + "\n")


def save_run_card(
    output_dir: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Writes standardized val_metrics.json and run_card.yaml into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    (out / "val_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    run_card = {
        "experiment": config.get("experiment", {}),
        "data": config.get("data", {}),
        "model": config.get("model", {}),
        "training": config.get("training", {}),
        "evaluation_results": metrics,
        "meta": extra_meta or {},
    }
    (out / "run_card.yaml").write_text(
        yaml.safe_dump(run_card, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return out / "run_card.yaml"
