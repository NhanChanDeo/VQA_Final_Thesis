"""
Shared resolution, alias/fallback, and manifest-lookup utilities for EVALUATION/ALT_THREE_SPLITS.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence
import pyarrow.parquet as pq


def normalize_answer(s: Optional[str]) -> str:
    """Standard lowercase and whitespace collapse matching TRAIN/src/metrics.py."""
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s).lower().strip())

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT / "DATA_PIPELINE" / "ALT_THREE_SPLITS" / "splits" / "crossvqa_split_manifest_pooled.parquet"
)

EXP_FOLDER_MAP: Dict[str, str] = {
    "Z0": "Z0",
    "B1": "B1_target_only",
    "B2": "B2_source_only",
    "B3": "B3_joint",
    "B3_2ep": "B3_joint",
    "B4": "B4_seq_doc2text",
    "B5": "B5_seq_text2doc",
    "B6": "B6_ind_dual_hard",
    "B6_soft": "B6_ind_dual_soft",
    "M1": "M1_dual_lora",
    "M1_hard": "M1_dual_lora_hard",
    "M2": "M2_dual_lora_align",
    "M3": "M3_curriculum",
}


def resolve_run_dir(
    runs_root: Path,
    model: str,
    namespace: str,
    exp: str,
    seed: int,
    few_shot_pct: int = 100,
) -> Path:
    """Resolves canonical run artifact directory matching TRAIN/ALT_THREE_SPLITS/scripts/_common.py."""
    if exp == "Z0":
        return runs_root / model / "Z0"
    if exp == "B3_2ep":
        return runs_root / model / "ebs64_v2_b3_2ep" / "B3_joint" / f"seed_{int(seed)}"
    exp_dir = EXP_FOLDER_MAP.get(exp, exp)
    ns = namespace.strip().strip("/")
    base = runs_root / model / ns if ns else runs_root / model
    if int(few_shot_pct) < 100:
        return base / "few_shot" / f"{exp}_pct_{int(few_shot_pct):02d}" / f"seed_{int(seed)}"
    return base / exp_dir / f"seed_{int(seed)}"


def parse_exp_aliases(alias_items: Optional[Sequence[str]]) -> Dict[str, str]:
    """Parses --exp_alias entries of the form LOGICAL_EXP=TARGET_SPEC."""
    aliases: Dict[str, str] = {}
    if not alias_items:
        return aliases
    for item in alias_items:
        if "=" not in item:
            raise ValueError(f"Invalid --exp_alias '{item}'. Expected format: LOGICAL=TARGET (e.g. M2=M2_dual_lora_align_infonce).")
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise ValueError(f"Empty key or target in --exp_alias '{item}'.")
        aliases[k] = v
    return aliases


def resolve_run_with_fallback(
    runs_root: Path,
    model: str,
    namespace: str,
    exp: str,
    seed: int,
    few_shot_pct: int = 100,
    eval_split: Optional[str] = "validation",
    aliases: Optional[Dict[str, str]] = None,
    fallback_namespaces: Optional[Sequence[str]] = None,
    require_files: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Resolves a run directory supporting explicit --exp_alias overrides and --fallback_namespaces.

    If `eval_split` is provided and `require_files` is None, requires both
    `preds_{eval_split}_docvqa.jsonl` and `preds_{eval_split}_textvqa.jsonl`.
    """
    aliases = aliases or {}
    alias_spec = aliases.get(exp)
    alias_applied = alias_spec is not None
    effective_spec = alias_spec or exp

    if require_files is not None:
        req = list(require_files)
    elif eval_split is not None:
        req = [f"preds_{eval_split}_docvqa.jsonl", f"preds_{eval_split}_textvqa.jsonl"]
    else:
        req = ["train_log.jsonl"]

    ns_chain: List[str] = [namespace]
    for fb in fallback_namespaces or ():
        if fb not in ns_chain:
            ns_chain.append(fb)
    if effective_spec == "Z0" and "" not in ns_chain:
        ns_chain.append("")

    candidates: List[tuple[str, Path, bool]] = []
    # Direct path relative to runs_root/model when alias specifies nested subpath
    if alias_applied and "/" in effective_spec:
        rel_cand = runs_root / model / Path(effective_spec)
        candidates.append((effective_spec.split("/", 1)[0], rel_cand, True))

    if effective_spec == "B3_2ep":
        cand = resolve_run_dir(runs_root, model, "ebs64_v2_b3_2ep", "B3_2ep", seed, few_shot_pct=few_shot_pct)
        candidates.append(("ebs64_v2_b3_2ep", cand, False))
    else:
        for idx, ns in enumerate(ns_chain):
            is_fb = idx > 0
            if effective_spec in EXP_FOLDER_MAP:
                cand = resolve_run_dir(runs_root, model, ns, effective_spec, seed, few_shot_pct=few_shot_pct)
                candidates.append((ns or "default", cand, is_fb))
            else:
                ns_base = runs_root / model / ns if ns else runs_root / model
                if int(few_shot_pct) < 100:
                    candidates.append(
                        (ns or "default", ns_base / "few_shot" / f"{effective_spec}_pct_{int(few_shot_pct):02d}" / f"seed_{int(seed)}", is_fb)
                    )
                candidates.append((ns or "default", ns_base / effective_spec / f"seed_{int(seed)}", is_fb))
                candidates.append((ns or "default", ns_base / effective_spec, is_fb))

    for ns_label, cand_dir, is_fb in candidates:
        if cand_dir.exists() and all((cand_dir / fname).exists() for fname in req):
            return {
                "exp": exp,
                "resolved_spec": effective_spec,
                "alias_applied": alias_applied,
                "source_namespace": ns_label,
                "used_fallback": is_fb,
                "run_dir": cand_dir,
            }

    return {
        "exp": exp,
        "resolved_spec": effective_spec,
        "alias_applied": alias_applied,
        "source_namespace": namespace,
        "used_fallback": False,
        "run_dir": None,
    }


def load_manifest_lookup(
    manifest_path: Optional[Path] = None,
    split_filter: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Loads sample_id -> {group_key, ocr_token_count, NEW_split, domain_type} from
    crossvqa_split_manifest_pooled.parquet if present locally.
    """
    path = manifest_path or DEFAULT_MANIFEST_PATH
    if not path.exists():
        return {}

    cols = ["sample_id", "group_key", "ocr_token_count", "NEW_split", "domain_type"]
    tbl = pq.read_table(path, columns=cols)
    lookup: Dict[str, Dict[str, Any]] = {}
    sids = tbl["sample_id"].to_pylist()
    gkeys = tbl["group_key"].to_pylist()
    ocrs = tbl["ocr_token_count"].to_pylist()
    splits = tbl["NEW_split"].to_pylist()
    doms = tbl["domain_type"].to_pylist()

    target_split = f"NEW_{split_filter}" if split_filter in ("train", "validation", "test") else split_filter
    for sid, gk, oc, nsp, dm in zip(sids, gkeys, ocrs, splits, doms):
        if target_split and nsp != target_split:
            continue
        lookup[str(sid)] = {
            "group_key": str(gk),
            "ocr_token_count": int(oc) if oc is not None else 0,
            "new_split": str(nsp),
            "domain_type": str(dm),
        }
    return lookup
