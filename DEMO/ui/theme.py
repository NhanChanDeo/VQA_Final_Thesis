"""
Gradio theme, CSS styling, and status banner formatting helpers for CrossVQA DEMO.
"""

from __future__ import annotations

import base64
import hashlib
import io
import html
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image
from DEMO.core.registry import HubRepoStatus, ModelSpec

MAX_RECENT_IMAGES = 5

CUSTOM_CSS = """
.crossvqa-banner {
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 10px;
    border-left: 5px solid #64748b;
    font-size: 0.94rem;
    line-height: 1.45;
}
.crossvqa-banner.ok {
    background: rgba(16, 185, 129, 0.10);
    border-left-color: #10b981;
}
.crossvqa-banner.warning {
    background: rgba(245, 158, 11, 0.12);
    border-left-color: #f59e0b;
}
.crossvqa-banner.error {
    background: rgba(239, 68, 68, 0.12);
    border-left-color: #ef4444;
}
.crossvqa-answer-box {
    border-radius: 10px;
    padding: 14px 16px;
    background: rgba(59, 130, 246, 0.08);
    border: 1px solid rgba(59, 130, 246, 0.25);
}
"""


def build_gradio_theme():
    import gradio as gr

    return gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
    )


def format_hub_status_html(status: HubRepoStatus, engine_summary: Optional[Dict[str, Any]] = None) -> str:
    """Renders runtime Hub privacy/access status banner (OK / WARNING / ERROR)."""
    badge_map = {
        "ok": ("OK", "#065f46", "#d1fae5"),
        "warning": ("WARNING", "#92400e", "#fef3c7"),
        "error": ("ERROR", "#991b1b", "#fee2e2"),
    }
    label, fg, bg = badge_map.get(status.level, ("INFO", "#1e293b", "#e2e8f0"))

    escaped_msg = html.escape(status.message)
    escaped_repo = html.escape(status.repo_id)
    escaped_vis = html.escape(status.visibility.upper())
    escaped_time = html.escape(status.checked_at_utc)

    runtime_bits: List[str] = []
    if engine_summary:
        if engine_summary.get("backbone_loaded"):
            bb_state = "Loaded in memory"
        elif engine_summary.get("backbone_cached"):
            bb_state = "Cached locally (loads on 1st run)"
        else:
            bb_state = "Not cached (~1 GB download on 1st run)"
        runtime_bits.append(
            f"Backbone: <code>{html.escape(str(engine_summary.get('backbone_repo_id', '')))}</code> ({bb_state})"
        )
        runtime_bits.append(
            f"Device: <code>{html.escape(str(engine_summary.get('device', 'cpu')))}</code> "
            f"(<code>{html.escape(str(engine_summary.get('dtype', 'float32')))}</code>)"
        )
        runtime_bits.append(f"Longest Edge: <code>{int(engine_summary.get('longest_edge', 1536))}</code>")
        cached = engine_summary.get("cached_adapters") or []
        total_adapters = int(engine_summary.get("total_adapters") or max(len(cached), 13))
        runtime_bits.append(f"Cached Adapters: <code>{len(cached)}/{total_adapters}</code>")

    runtime_line = " &nbsp;|&nbsp; ".join(runtime_bits)
    return (
        f'<div class="crossvqa-banner {html.escape(status.level)}">'
        f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">'
        f'<span style="background:{bg};color:{fg};padding:2px 8px;border-radius:999px;font-weight:700;font-size:0.8rem;">{label}</span>'
        f'<strong>HF Checkpoint Repo:</strong> <code>{escaped_repo}</code> '
        f'<span>(Visibility: <strong>{escaped_vis}</strong>, Checked: {escaped_time})</span>'
        f"</div>"
        f'<div style="margin-top:6px;">{escaped_msg}</div>'
        + (f'<div style="margin-top:6px;font-size:0.85rem;opacity:0.9;">{runtime_line}</div>' if runtime_line else "")
        + "</div>"
    )


def format_model_choices(specs: List[ModelSpec]) -> List[tuple[str, str]]:
    return [(f"{m.key} — {m.display_name.split('—', 1)[-1].strip()}", m.key) for m in specs]


def format_model_card_md(spec: ModelSpec, is_cached: bool) -> str:
    metrics = spec.test_metrics or {}
    doc_anls = metrics.get("docvqa_anls", "—")
    txt_acc = metrics.get("textvqa_acc", "—")
    hm = metrics.get("harmonic_mean", "—")
    cache_label = "Cached locally" if is_cached else "Lazy download from HF Hub on first run"
    subpath_str = f"`{spec.hf_subpath}`" if spec.hf_subpath else "`None (Base Backbone)`"
    arch_str = (
        f" · **Routing Mode:** `{spec.routing_mode}` (`Dual-LoRA`)"
        if spec.adapter_type == "dual_lora"
        else ""
    )
    return (
        f"### `{spec.key}` — {spec.display_name}\n"
        f"{spec.description}\n\n"
        f"- **Held-Out `NEW_test`:** DocVQA ANLS **{doc_anls}%** | TextVQA Acc **{txt_acc}%** | HM **{hm}%**\n"
        f"- **Checkpoint Subpath:** {subpath_str} · **Cache Status:** {cache_label}{arch_str}"
    )


def parse_ground_truths(raw_gt: str) -> Optional[List[str]]:
    if not raw_gt or not raw_gt.strip():
        return None
    parts = [p.strip() for p in raw_gt.split("|") if p.strip()]
    if len(parts) == 1 and "," in parts[0]:
        parts = [p.strip() for p in parts[0].split(",") if p.strip()]
    return parts or None


def image_fingerprint(img: Optional[Image.Image]) -> Optional[str]:
    """Computes a stable perceptual+size fingerprint resilient to browser transport re-encoding."""
    if img is None:
        return None
    thumb = img.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
    # Quantize to 4-bit per channel so minor transport rounding does not create duplicates
    quantized = bytes(b >> 4 for b in thumb.tobytes())
    h = hashlib.sha256()
    h.update(f"{img.size[0]}x{img.size[1]}:".encode("utf-8"))
    h.update(quantized)
    return h.hexdigest()


def push_recent_image(
    recent_items: Optional[List[Dict[str, Any]]],
    img: Optional[Image.Image],
    max_items: int = MAX_RECENT_IMAGES,
) -> List[Dict[str, Any]]:
    """
    Inserts or promotes `img` to the front of the MRU recent-images list (capped at `max_items`).
    Passing `img=None` preserves the existing history unchanged.
    """
    items = list(recent_items or [])
    if img is None:
        return items[:max_items]

    fp = image_fingerprint(img)
    deduped = [item for item in items if item.get("id") != fp]
    entry = {
        "id": fp,
        "image": img.copy(),
        "caption": f"{img.width}x{img.height}",
    }
    return [entry, *deduped][:max_items]


def recent_gallery_items(recent_items: Optional[List[Dict[str, Any]]]) -> List[Tuple[Image.Image, str]]:
    """Formats MRU recent-images state for gr.Gallery."""
    return [
        (item["image"], f"#{idx + 1} ({item['caption']})")
        for idx, item in enumerate(recent_items or [])
        if item.get("image") is not None
    ]


def serialize_recent_images(
    recent_items: Optional[List[Dict[str, Any]]],
    max_items: int = MAX_RECENT_IMAGES,
    max_edge: int = 512,
    jpeg_quality: int = 80,
) -> List[Dict[str, str]]:
    """
    Serializes MRU recent images into compact JSON-safe entries for gr.BrowserState (localStorage).
    Uses downscaled JPEG data URLs so 5 items stay well under browser ~5 MB storage limits.
    """
    payload: List[Dict[str, str]] = []
    for item in (recent_items or [])[:max_items]:
        img = item.get("image")
        if img is None:
            continue
        rgb = img.convert("RGB")
        if max(rgb.size) > max_edge:
            rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload.append(
            {
                "id": str(item.get("id") or image_fingerprint(img) or ""),
                "caption": str(item.get("caption") or f"{img.width}x{img.height}"),
                "data_url": f"data:image/jpeg;base64,{b64}",
            }
        )
    return payload


def deserialize_recent_images(
    stored_items: Optional[Any],
    max_items: int = MAX_RECENT_IMAGES,
) -> List[Dict[str, Any]]:
    """
    Hydrates in-memory MRU recent-images entries from gr.BrowserState JSON payload.
    Gracefully skips missing or corrupted entries.
    """
    if not isinstance(stored_items, list):
        return []
    hydrated: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in stored_items:
        if not isinstance(entry, dict):
            continue
        data_url = entry.get("data_url")
        if not isinstance(data_url, str) or "," not in data_url:
            continue
        try:
            _, b64_part = data_url.split(",", 1)
            raw_bytes = base64.b64decode(b64_part)
            with Image.open(io.BytesIO(raw_bytes)) as decoded:
                img = decoded.convert("RGB").copy()
        except Exception:
            continue
        item_id = str(entry.get("id") or image_fingerprint(img) or "")
        if not item_id or item_id in seen_ids:
            continue
        seen_ids.add(item_id)
        hydrated.append(
            {
                "id": item_id,
                "image": img,
                "caption": str(entry.get("caption") or f"{img.width}x{img.height}"),
            }
        )
        if len(hydrated) >= max_items:
            break
    return hydrated
