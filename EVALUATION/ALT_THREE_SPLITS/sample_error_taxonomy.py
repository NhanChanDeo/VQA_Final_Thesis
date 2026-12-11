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

try:
    from TRAIN.src.metrics import normalize_vqa_answer  # noqa: E402
except Exception:
    normalize_vqa_answer = None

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
    s = normalize_vqa_answer(text) if normalize_vqa_answer is not None else normalize_answer(text)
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
    norm_fn = normalize_vqa_answer if (domain == "textvqa" and normalize_vqa_answer is not None) else normalize_answer
    norm_pred_vqa = norm_fn(str(prediction))
    vqa_answers = [norm_fn(str(a)) for a in (answers or [])]
    vqa_cnt = Counter(vqa_answers) if vqa_answers else Counter()
    vqa_max_agree = vqa_cnt.most_common(1)[0][1] if vqa_cnt else 0
    vqa_pred_agree = vqa_cnt.get(norm_pred_vqa, 0)

    if domain == "textvqa" and vqa_answers:
        if any("unanswerable" in a for a in vqa_answers):
            return "E6", "unanswerable_gt_present", vqa_max_agree
        if 1 <= vqa_pred_agree < 3 and vqa_accuracy < 1.0:
            return "E6", f"matches_minority_annotator({vqa_pred_agree}/{len(vqa_answers)})", vqa_max_agree
        if vqa_max_agree <= 3:
            return "E6", f"low_annotator_consensus(max={vqa_max_agree}/{len(vqa_answers)})", vqa_max_agree

    # E5: Zero upstream OCR tokens
    if ocr_token_count == 0:
        return "E5", "zero_ocr_tokens_on_image", vqa_max_agree

    # E1: Partial optical similarity (character typo / blur artifact)
    if (domain == "docvqa" and 0.25 <= anls < 0.5) or (domain == "textvqa" and 0.40 <= anls < 0.85 and vqa_accuracy == 0.0):
        return "E1", f"partial_string_similarity(anls={anls:.3f})", vqa_max_agree

    return "", "needs_visual_review(E1/E2/E3)", vqa_max_agree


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
    n_per_domain: Optional[int] = None,
    threshold: float = 0.5,
    seed: int = 42,
    manifest_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    if n_per_domain is not None:
        n_docvqa = n_per_domain
        n_textvqa = n_per_domain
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
    parser.add_argument("--export_review_kit", action="store_true", help="Fetch images/OCR boxes and generate interactive Partner Manual Visual Inspection HTML + contact sheets.")
    parser.add_argument("--review_csv", default=None, help="Existing error_taxonomy_*.csv to build the review kit from (skips re-sampling when set).")
    parser.add_argument("--local_data_dir", default=None, help="Optional local directory with docvqa/data & textvqa/data parquet shards.")
    parser.add_argument("--kit_dir", default=None, help="Output directory for error_review_kit (defaults to {out_dir}/error_review_kit).")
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

    if args.review_csv and args.export_review_kit:
        rev_p = Path(args.review_csv)
        kit_p = Path(args.kit_dir) if args.kit_dir else (rev_p.parent / "error_review_kit")
        export_partner_review_kit(
            csv_path=rev_p,
            kit_dir=kit_p,
            eval_split=args.eval_split,
            local_data_dir=Path(args.local_data_dir) if args.local_data_dir else None,
        )
        return

    last_csv: Optional[Path] = None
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
        last_csv = csv_p

    if args.export_review_kit and last_csv is not None:
        kit_p = Path(args.kit_dir) if args.kit_dir else (last_csv.parent / "error_review_kit")
        export_partner_review_kit(
            csv_path=last_csv,
            kit_dir=kit_p,
            eval_split=args.eval_split,
            local_data_dir=Path(args.local_data_dir) if args.local_data_dir else None,
        )


def _fetch_images_and_ocr_for_samples(
    rows: List[Dict[str, str]],
    eval_split: str,
    local_data_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fetches raw PIL images + [0, 1000] OCR tokens/boxes from canonical HF parquet shards."""
    import io
    from PIL import Image
    import pyarrow.parquet as pq

    by_domain: Dict[str, set[str]] = {"docvqa": set(), "textvqa": set()}
    for r in rows:
        dom = (r.get("domain") or "").strip().lower()
        sid = (r.get("sample_id") or "").strip()
        if dom in by_domain and sid:
            by_domain[dom].add(sid)

    payloads: Dict[str, Dict[str, Any]] = {}
    cache_root = local_data_dir or (REPO_ROOT / "DATA_PIPELINE" / "cache" / "hf_shards")
    repo_map = {"docvqa": "gamusa/docvqa-canonical", "textvqa": "gamusa/textvqa-canonical"}

    for dom, target_ids in by_domain.items():
        if not target_ids:
            continue
        ds_dir = cache_root / dom
        shard_paths = sorted((ds_dir / "data").glob(f"{eval_split}-*.parquet"))
        if not shard_paths:
            from huggingface_hub import snapshot_download

            token = None
            env_p = REPO_ROOT / ".env"
            if env_p.exists():
                for line in env_p.read_text(encoding="utf-8").splitlines():
                    if line.startswith("HF_TOKEN="):
                        token = line.split("=", 1)[1].strip().strip('"').strip("'")
            snapshot_download(
                repo_id=repo_map[dom],
                repo_type="dataset",
                revision="three-splits",
                allow_patterns=[f"data/{eval_split}-*.parquet"],
                local_dir=str(ds_dir),
                token=token,
            )
            shard_paths = sorted((ds_dir / "data").glob(f"{eval_split}-*.parquet"))

        remaining = set(target_ids)
        for sp in shard_paths:
            if not remaining:
                break
            pf = pq.ParquetFile(sp)
            avail_cols = pf.schema_arrow.names
            wanted_cols = [c for c in ("sample_id", "image", "ocr_tokens", "ocr_boxes") if c in avail_cols]
            for rg_idx in range(pf.num_row_groups):
                if not remaining:
                    break
                rg_ids_tbl = pf.read_row_group(rg_idx, columns=["sample_id"])
                rg_ids = {str(x) for x in rg_ids_tbl["sample_id"].to_pylist()}
                if not (rg_ids & remaining):
                    continue
                for batch in pf.iter_batches(batch_size=16, row_groups=[rg_idx], columns=wanted_cols):
                    bdict = batch.to_pydict()
                    sids = bdict["sample_id"]
                    imgs = bdict["image"]
                    toks = bdict.get("ocr_tokens") or [None] * len(sids)
                    boxes = bdict.get("ocr_boxes") or [None] * len(sids)
                    for sid, img_raw, t_list, b_list in zip(sids, imgs, toks, boxes):
                        sid_s = str(sid)
                        if sid_s not in remaining:
                            continue
                        if isinstance(img_raw, dict) and img_raw.get("bytes"):
                            pil = Image.open(io.BytesIO(img_raw["bytes"])).convert("RGB")
                        elif isinstance(img_raw, bytes):
                            pil = Image.open(io.BytesIO(img_raw)).convert("RGB")
                        elif isinstance(img_raw, Image.Image):
                            pil = img_raw.convert("RGB")
                        else:
                            continue
                        payloads[sid_s] = {
                            "image": pil,
                            "ocr_tokens": list(t_list or []),
                            "ocr_boxes": list(b_list or []),
                        }
                        remaining.remove(sid_s)
                        if not remaining:
                            break
    return payloads


def _render_contact_sheets(
    rows: List[Dict[str, str]],
    img_dir: Path,
    sheets_dir: Path,
    per_sheet: int = 16,
) -> List[Path]:
    """Renders 4x4 numbered visual contact sheets with Question / Pred / GT captions for offline visual audit."""
    from PIL import Image, ImageDraw, ImageFont

    sheets_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    out_paths: List[Path] = []
    cols, cell_w, cell_h = 4, 460, 420
    img_box_h = 270

    for s_idx in range(0, len(rows), per_sheet):
        batch = rows[s_idx : s_idx + per_sheet]
        n_rows = (len(batch) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * cell_w, n_rows * cell_h), color=(250, 250, 252))
        draw = ImageDraw.Draw(canvas)
        for i, r in enumerate(batch):
            rr, cc = divmod(i, cols)
            x0, y0 = cc * cell_w, rr * cell_h
            draw.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 3, y0 + cell_h - 3], outline=(200, 205, 215), width=2)
            tid = r["taxonomy_id"]
            img_p = img_dir / f"{tid}.jpg"
            if img_p.exists():
                im = Image.open(img_p).convert("RGB")
                im.thumbnail((cell_w - 16, img_box_h - 8), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + 6))
            ty = y0 + img_box_h + 2
            score_txt = f"ANLS={r.get('anls')}" if r.get("domain") == "docvqa" else f"VQA={r.get('vqa_accuracy')}"
            sugg = r.get("suggested_class_E1_to_E7") or "-"
            hdr = f"{tid} | {r.get('domain')} | {score_txt} | OCR={r.get('ocr_token_count')} | Hint={sugg}"
            q_txt = "Q: " + (r.get("question") or "").replace("\n", " ")[:68]
            p_txt = "P: " + (r.get("prediction") or "").replace("\n", " ")[:68]
            g_txt = "GT: " + (r.get("ground_truths") or "").replace("\n", " ")[:68]
            cur_cls = (r.get("error_class_E1_to_E7") or "").strip()
            if cur_cls:
                hdr += f" -> [{cur_cls}]"
            draw.text((x0 + 8, ty), hdr[:72], fill=(20, 45, 110), font=font)
            draw.text((x0 + 8, ty + 20), q_txt, fill=(15, 15, 15), font=font)
            draw.text((x0 + 8, ty + 42), p_txt, fill=(165, 35, 35), font=font)
            draw.text((x0 + 8, ty + 64), g_txt, fill=(15, 115, 45), font=font)
        sheet_p = sheets_dir / f"sheet_{(s_idx // per_sheet) + 1:02d}.jpg"
        canvas.save(sheet_p, format="JPEG", quality=88)
        out_paths.append(sheet_p)
    return out_paths


def _render_partner_html(
    reviewer_name: str,
    reviewer_id: str,
    subset_rows: List[Dict[str, Any]],
    overlap_ids: set[str],
    out_html: Path,
) -> None:
    """Writes a self-contained offline HTML5 + Canvas visual taxonomy review tool for manual inspection."""
    payload = []
    for r in subset_rows:
        item = dict(r)
        item["is_overlap"] = r["taxonomy_id"] in overlap_ids
        payload.append(item)
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    classes_json = json.dumps(ERROR_TAXONOMY_CLASSES, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<title>CrossVQA Manual Error Review — {reviewer_name}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ background: #1e293b; padding: 12px 20px; border-bottom: 1px solid #334155; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
  .badge {{ background: #334155; padding: 4px 10px; border-radius: 6px; font-size: 13px; }}
  .overlap {{ background: #7c2d12; color: #fed7aa; font-weight: 700; }}
  .main {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; padding: 16px; max-width: 1440px; margin: 0 auto; }}
  @media (max-width: 960px) {{ .main {{ grid-template-columns: 1fr; }} }}
  .panel {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .canvas-wrap {{ position: relative; text-align: center; background: #020617; border-radius: 8px; overflow: hidden; min-height: 360px; }}
  #imgCanvas {{ max-width: 100%; max-height: 70vh; cursor: zoom-in; }}
  .meta-row {{ margin: 8px 0; line-height: 1.45; font-size: 14px; }}
  .lbl {{ color: #94a3b8; font-weight: 600; }}
  .pred {{ color: #fca5a5; font-weight: 600; }}
  .gt {{ color: #86efac; font-weight: 600; }}
  .cls-grid {{ display: grid; grid-template-columns: 1fr; gap: 6px; margin-top: 10px; }}
  .cls-btn {{ text-align: left; padding: 9px 12px; border: 1px solid #475569; background: #0f172a; color: #e2e8f0; border-radius: 7px; cursor: pointer; font-size: 13.5px; }}
  .cls-btn:hover {{ border-color: #38bdf8; }}
  .cls-btn.active {{ background: #0284c7; border-color: #7dd3fc; color: #ffffff; font-weight: 700; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }}
  button, select {{ background: #334155; color: #f8fafc; border: 1px solid #475569; padding: 7px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }}
  button.primary {{ background: #16a34a; border-color: #22c55e; font-weight: 700; }}
  textarea {{ width: 100%; min-height: 60px; margin-top: 8px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 8px; box-sizing: border-box; }}
  .hint-box {{ margin-top: 8px; padding: 8px 10px; border-radius: 6px; background: #172554; border: 1px solid #1d4ed8; font-size: 13px; }}
  .kbd {{ background: #475569; padding: 1px 5px; border-radius: 4px; font-family: monospace; font-size: 12px; }}
</style>
</head>
<body>
<header>
  <div>
    <strong>CrossVQA E1–E7 Visual Error Inspection</strong> — Reviewer: <span class="badge">{reviewer_name} ({reviewer_id})</span>
    <span id="progressBadge" class="badge">0 / 0 labeled</span>
  </div>
  <div class="controls" style="margin-top:0">
    <select id="filterSel">
      <option value="all">All Assigned</option>
      <option value="unlabeled">Unlabeled Only</option>
      <option value="overlap">Shared Overlap (Cohen's κ)</option>
      <option value="docvqa">DocVQA Only</option>
      <option value="textvqa">TextVQA Only</option>
    </select>
    <label style="font-size:13px"><input type="checkbox" id="blindChk" checked/> Blind Mode (hide hints)</label>
    <label style="font-size:13px"><input type="checkbox" id="ocrChk" checked/> OCR Boxes</label>
    <button onclick="importCSV()">Import CSV</button>
    <button class="primary" onclick="exportCSV()">Export CSV</button>
  </div>
</header>
<div class="main">
  <div class="panel">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <span id="sampleTitle" style="font-weight:700;font-size:16px;"></span>
      <span id="overlapBadge" class="badge overlap" style="display:none;">SHARED OVERLAP (κ)</span>
    </div>
    <div class="canvas-wrap"><canvas id="imgCanvas"></canvas></div>
    <div class="controls">
      <button onclick="move(-1)">← Prev</button>
      <button onclick="move(1)">Next →</button>
      <span style="font-size:12px;color:#94a3b8;">Hotkeys: <span class="kbd">1</span>–<span class="kbd">7</span> classify & advance, <span class="kbd">←</span>/<span class="kbd">→</span> navigate, <span class="kbd">O</span> OCR, <span class="kbd">B</span> Blind</span>
    </div>
  </div>
  <div class="panel">
    <div class="meta-row"><span class="lbl">Domain / Sample:</span> <span id="mMeta"></span></div>
    <div class="meta-row"><span class="lbl">Scores & Metadata:</span> <span id="mScore"></span></div>
    <div class="meta-row"><span class="lbl">Question:</span> <span id="mQ"></span></div>
    <div class="meta-row"><span class="lbl">Model Prediction (B4):</span> <span id="mPred" class="pred"></span></div>
    <div class="meta-row"><span class="lbl">Ground Truth(s):</span> <span id="mGT" class="gt"></span></div>
    <div id="hintBox" class="hint-box" style="display:none;"></div>
    <div class="cls-grid" id="clsGrid"></div>
    <textarea id="notesBox" placeholder="Optional visual reviewer notes (e.g., blurry watermark, table row shift, minority answer match)..."></textarea>
  </div>
</div>
<input type="file" id="csvInput" accept=".csv" style="display:none"/>
<script>
const REVIEWER_ID = {json.dumps(reviewer_id)};
const STORAGE_KEY = "crossvqa_err_review_" + REVIEWER_ID;
const CLASSES = {classes_json};
const RAW_ROWS = {data_json};
let saved = {{}};
try {{ saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}"); }} catch(e) {{}}
let filtered = RAW_ROWS.slice();
let curIdx = 0;

function saveState() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(saved)); }} catch(e) {{}}
  updateProgress();
}}

function getEffRow(r) {{
  const ov = saved[r.taxonomy_id] || {{}};
  return {{
    ...r,
    error_class_E1_to_E7: (ov.cls !== undefined ? ov.cls : (r.error_class_E1_to_E7 || "")),
    notes: (ov.notes !== undefined ? ov.notes : (r.notes || "")),
    reviewed_at: ov.reviewed_at || r.reviewed_at || ""
  }};
}}

function updateProgress() {{
  const done = RAW_ROWS.filter(r => getEffRow(r).error_class_E1_to_E7.trim() !== "").length;
  document.getElementById("progressBadge").textContent = `${{done}} / ${{RAW_ROWS.length}} labeled`;
}}

function applyFilter() {{
  const mode = document.getElementById("filterSel").value;
  filtered = RAW_ROWS.filter(r => {{
    const eff = getEffRow(r);
    if (mode === "unlabeled") return eff.error_class_E1_to_E7.trim() === "";
    if (mode === "overlap") return !!r.is_overlap;
    if (mode === "docvqa" || mode === "textvqa") return r.domain === mode;
    return true;
  }});
  curIdx = 0;
  render();
}}

function render() {{
  updateProgress();
  if (filtered.length === 0) {{
    document.getElementById("sampleTitle").textContent = "No samples match current filter.";
    return;
  }}
  if (curIdx < 0) curIdx = 0;
  if (curIdx >= filtered.length) curIdx = filtered.length - 1;
  const r = getEffRow(filtered[curIdx]);
  document.getElementById("sampleTitle").textContent = `[${{curIdx + 1}}/${{filtered.length}}] ${{r.taxonomy_id}} (${{r.sample_id}})`;
  document.getElementById("overlapBadge").style.display = r.is_overlap ? "inline-block" : "none";
  document.getElementById("mMeta").textContent = `${{r.domain}} | group_key=${{r.group_key}} | tier=${{r.error_tier}}`;
  document.getElementById("mScore").textContent = `ANLS=${{r.anls}} | VQA=${{r.vqa_accuracy}} | OCR_tokens=${{r.ocr_token_count}} | agree=${{r.annotator_max_agree || "N/A"}}`;
  document.getElementById("mQ").textContent = r.question;
  document.getElementById("mPred").textContent = r.prediction || "(empty)";
  document.getElementById("mGT").textContent = r.ground_truths;

  const blind = document.getElementById("blindChk").checked;
  const hb = document.getElementById("hintBox");
  if (!blind && (r.suggested_class_E1_to_E7 || r.pretag_reason)) {{
    hb.style.display = "block";
    hb.textContent = `Pre-tag hint: ${{r.suggested_class_E1_to_E7 || "None"}} (${{r.pretag_reason}})`;
  }} else {{
    hb.style.display = "none";
  }}

  const grid = document.getElementById("clsGrid");
  grid.innerHTML = "";
  Object.entries(CLASSES).forEach(([code, desc], idx) => {{
    const btn = document.createElement("button");
    btn.className = "cls-btn" + (r.error_class_E1_to_E7 === code ? " active" : "");
    btn.textContent = `[${{idx + 1}}] ${{code}} — ${{desc}}`;
    btn.onclick = () => assignClass(code, false);
    grid.appendChild(btn);
  }});
  document.getElementById("notesBox").value = r.notes || "";
  drawImage(r);
}}

function drawImage(r) {{
  const canvas = document.getElementById("imgCanvas");
  const ctx = canvas.getContext("2d");
  const img = new Image();
  img.onload = () => {{
    canvas.width = img.width;
    canvas.height = img.height;
    ctx.drawImage(img, 0, 0);
    if (document.getElementById("ocrChk").checked && Array.isArray(r.ocr_boxes)) {{
      ctx.strokeStyle = "rgba(34, 197, 94, 0.78)";
      ctx.lineWidth = Math.max(1.5, img.width / 500);
      r.ocr_boxes.slice(0, 120).forEach(b => {{
        if (!Array.isArray(b) || b.length < 4) return;
        const x = (b[0] / 1000.0) * img.width;
        const y = (b[1] / 1000.0) * img.height;
        const w = ((b[2] - b[0]) / 1000.0) * img.width;
        const h = ((b[3] - b[1]) / 1000.0) * img.height;
        ctx.strokeRect(x, y, w, h);
      }});
    }}
  }};
  img.src = "images/" + r.taxonomy_id + ".jpg";
}}

function assignClass(code, advance) {{
  const r = filtered[curIdx];
  saved[r.taxonomy_id] = {{
    cls: code,
    notes: document.getElementById("notesBox").value,
    reviewed_at: new Date().toISOString()
  }};
  saveState();
  if (advance && curIdx < filtered.length - 1) curIdx++;
  render();
}}

function move(delta) {{
  if (filtered.length > 0) {{
    const r = filtered[curIdx];
    const noteVal = document.getElementById("notesBox").value;
    if (saved[r.taxonomy_id] || noteVal.trim() !== "") {{
      saved[r.taxonomy_id] = {{
        cls: (saved[r.taxonomy_id] ? saved[r.taxonomy_id].cls : (r.error_class_E1_to_E7 || "")),
        notes: noteVal,
        reviewed_at: (saved[r.taxonomy_id] ? saved[r.taxonomy_id].reviewed_at : "") || new Date().toISOString()
      }};
      saveState();
    }}
  }}
  curIdx = Math.max(0, Math.min(filtered.length - 1, curIdx + delta));
  render();
}}

function csvCell(v) {{
  const s = String(v === undefined || v === null ? "" : v);
  return (s.includes(",") || s.includes('"') || s.includes("\\n")) ? '"' + s.replace(/"/g, '""') + '"' : s;
}}

function exportCSV() {{
  const cols = ["taxonomy_id","domain","sample_id","group_key","ocr_token_count","annotator_max_agree","pred_word_count","question","prediction","ground_truths","anls","vqa_accuracy","error_tier","suggested_class_E1_to_E7","pretag_reason","error_class_E1_to_E7","notes","annotator_id","reviewed_at"];
  const lines = [cols.join(",")];
  RAW_ROWS.forEach(raw => {{
    const r = getEffRow(raw);
    r.annotator_id = REVIEWER_ID;
    lines.push(cols.map(c => csvCell(r[c])).join(","));
  }});
  const blob = new Blob(["\\uFEFF" + lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `error_taxonomy_${{REVIEWER_ID}}.csv`;
  a.click();
}}

function importCSV() {{
  document.getElementById("csvInput").click();
}}

document.getElementById("csvInput").addEventListener("change", (ev) => {{
  const f = ev.target.files[0];
  if (!f) return;
  const reader = new FileReader();
  reader.onload = (e) => {{
    const txt = e.target.result;
    // Parse standard RFC4180 CSV
    const rows = []; let row = [], cell = "", inQ = false;
    for (let i = 0; i < txt.length; i++) {{
      const ch = txt[i];
      if (inQ) {{
        if (ch === '"' && txt[i+1] === '"') {{ cell += '"'; i++; }}
        else if (ch === '"') inQ = false;
        else cell += ch;
      }} else {{
        if (ch === '"') inQ = true;
        else if (ch === ',') {{ row.push(cell); cell = ""; }}
        else if (ch === '\\n' || ch === '\\r') {{
          if (ch === '\\r' && txt[i+1] === '\\n') i++;
          row.push(cell); if (row.some(x => x !== "")) rows.push(row);
          row = []; cell = "";
        }} else cell += ch;
      }}
    }}
    if (cell !== "" || row.length > 0) {{ row.push(cell); rows.push(row); }}
    if (rows.length < 2) return;
    const hdr = rows[0].map(h => h.replace(/^\\uFEFF/, "").trim());
    const tidI = hdr.indexOf("taxonomy_id"), clsI = hdr.indexOf("error_class_E1_to_E7"), noteI = hdr.indexOf("notes");
    rows.slice(1).forEach(r => {{
      if (tidI >= 0 && clsI >= 0) {{
        saved[r[tidI].trim()] = {{ cls: (r[clsI] || "").trim(), notes: (noteI >= 0 ? r[noteI] : ""), reviewed_at: new Date().toISOString() }};
      }}
    }});
    saveState();
    render();
  }};
  reader.readAsText(f, "utf-8");
}});

document.getElementById("filterSel").addEventListener("change", applyFilter);
document.getElementById("blindChk").addEventListener("change", render);
document.getElementById("ocrChk").addEventListener("change", render);
document.getElementById("notesBox").addEventListener("blur", () => move(0));
document.addEventListener("keydown", (e) => {{
  if (document.activeElement.tagName === "TEXTAREA" || document.activeElement.tagName === "SELECT") return;
  if (e.key >= "1" && e.key <= "7") assignClass("E" + e.key, true);
  else if (e.key === "ArrowRight") move(1);
  else if (e.key === "ArrowLeft") move(-1);
  else if (e.key.toLowerCase() === "o") {{ document.getElementById("ocrChk").checked = !document.getElementById("ocrChk").checked; render(); }}
  else if (e.key.toLowerCase() === "b") {{ document.getElementById("blindChk").checked = !document.getElementById("blindChk").checked; render(); }}
}});
render();
</script>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def export_partner_review_kit(
    csv_path: Path,
    kit_dir: Path,
    eval_split: str = "test",
    local_data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Exports visual inspection assets for all sampled error rows:
      - Cached JPEG images (`images/ERR_XXX.jpg`)
      - 4x4 labeled contact sheets (`contact_sheets/sheet_XX.jpg`)
      - Partner 1 (Tung, 110 items) & Partner 2 (Tai, 110 items) offline HTML manual review apps
        sharing 20 double-annotated overlap items (10 DocVQA + 10 TextVQA) for Cohen's kappa
      - Unified 200-sample `all_200_review.html` + partner CSV assignment sheets
    """
    with csv_path.open("r", encoding="utf-8-sig") as f:
        rows: List[Dict[str, str]] = list(csv.DictReader(f))

    kit_dir.mkdir(parents=True, exist_ok=True)
    img_dir = kit_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir = kit_dir / "contact_sheets"

    payloads = _fetch_images_and_ocr_for_samples(rows, eval_split=eval_split, local_data_dir=local_data_dir)
    enriched: List[Dict[str, Any]] = []
    for r in rows:
        sid = (r.get("sample_id") or "").strip()
        tid = (r.get("taxonomy_id") or "").strip()
        pl_info = payloads.get(sid, {})
        pil = pl_info.get("image")
        img_out = img_dir / f"{tid}.jpg"
        if pil is not None and not img_out.exists():
            im_save = pil.copy()
            im_save.thumbnail((1000, 1000))
            im_save.save(img_out, format="JPEG", quality=85)
        item: Dict[str, Any] = dict(r)
        item["ocr_tokens"] = pl_info.get("ocr_tokens", [])
        item["ocr_boxes"] = pl_info.get("ocr_boxes", [])
        enriched.append(item)

    contact_sheets = _render_contact_sheets(rows, img_dir=img_dir, sheets_dir=sheets_dir, per_sheet=16)

    # Split per domain: Partner 1 takes first 55% of each domain, Partner 2 takes last 55% (10% overlap each -> 20 total kappa pairs)
    doc_items = [r for r in enriched if r.get("domain") == "docvqa"]
    tv_items = [r for r in enriched if r.get("domain") == "textvqa"]

    def _split_overlap(dom_list: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], set[str]]:
        n = len(dom_list)
        if n < 20:
            return dom_list, dom_list, {x["taxonomy_id"] for x in dom_list}
        ov_n = max(10, n // 10)
        half = (n - ov_n) // 2
        p1 = dom_list[: half + ov_n]
        p2 = dom_list[half:]
        ov = {x["taxonomy_id"] for x in dom_list[half : half + ov_n]}
        return p1, p2, ov

    p1_doc, p2_doc, ov_doc = _split_overlap(doc_items)
    p1_tv, p2_tv, ov_tv = _split_overlap(tv_items)
    p1_rows = p1_doc + p1_tv
    p2_rows = p2_doc + p2_tv
    overlap_ids = ov_doc | ov_tv

    _render_partner_html("Tran Duy Tung (B22DCKH117)", "partner_1_tung", p1_rows, overlap_ids, kit_dir / "partner_1_tung_110.html")
    _render_partner_html("Hoang Duc Tai (B22DCKH105)", "partner_2_tai", p2_rows, overlap_ids, kit_dir / "partner_2_tai_110.html")
    _render_partner_html("All 200 Combined Audit", "all_200_audit", enriched, overlap_ids, kit_dir / "all_200_review.html")

    # Export clean CSV starter worksheets per partner
    base_cols = list(rows[0].keys()) if rows else []
    for pname, subset in (("partner_1_tung", p1_rows), ("partner_2_tai", p2_rows)):
        p_csv = kit_dir / f"assignment_{pname}.csv"
        with p_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=base_cols + ["is_overlap"])
            writer.writeheader()
            for r in subset:
                out_r = {c: r.get(c, "") for c in base_cols}
                out_r["is_overlap"] = "YES" if r["taxonomy_id"] in overlap_ids else "NO"
                writer.writerow(out_r)

    readme = f"""# CrossVQA Partner Manual Visual Inspection Kit ({eval_split})

## Design Protocol (200 Failures = 100 DocVQA + 100 TextVQA, Double-Blinded Overlap n={len(overlap_ids)})
- **Partner 1 (`Tran Duy Tung - B22DCKH117`)**: Open `partner_1_tung_110.html` ({len(p1_rows)} items: first {len(p1_doc)} DocVQA + first {len(p1_tv)} TextVQA).
- **Partner 2 (`Hoang Duc Tai - B22DCKH105`)**: Open `partner_2_tai_110.html` ({len(p2_rows)} items: last {len(p2_doc)} DocVQA + last {len(p2_tv)} TextVQA).
- **Shared Overlap Set (`Cohen's kappa`)**: **{len(overlap_ids)} items** ({len(ov_doc)} DocVQA + {len(ov_tv)} TextVQA) appear in BOTH partners' workbooks with **Blind Mode ON by default** (rule hints hidden).

## 3-Step Partner Workflow (Works Offline in Any Browser)
1. Double-click your HTML file directly (`partner_1_tung_110.html` or `partner_2_tai_110.html`).
2. Press keys `1`–`7` to classify each visual card (`O` toggles OCR boxes, `B` toggles Blind Mode, `←`/`→` navigate).
3. Click **Export CSV** when done to download `error_taxonomy_partner_1_tung.csv` and `error_taxonomy_partner_2_tai.csv`, then merge & compute Cohen's kappa:
   ```bash
   python EVALUATION/ALT_THREE_SPLITS/summarize_error_taxonomy.py \\
       --merge_partner_csvs path/to/error_taxonomy_partner_1_tung.csv path/to/error_taxonomy_partner_2_tai.csv \\
       --base_csv {csv_path.as_posix()} \\
       --merged_out {csv_path.as_posix()}
   ```
"""
    (kit_dir / "README_PARTNER_CHECK.md").write_text(readme, encoding="utf-8")
    print(
        f"Exported Partner Review Kit -> {kit_dir} | images={len(payloads)}/{len(rows)}, "
        f"sheets={len(contact_sheets)}, overlap_kappa={len(overlap_ids)}"
    )
    return {"images": len(payloads), "sheets": len(contact_sheets), "overlap": len(overlap_ids)}


if __name__ == "__main__":
    main()
