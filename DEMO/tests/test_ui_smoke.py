"""Offline smoke tests for Benchmark Dashboard, empty examples default, status banner, and Gradio UI build."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DEMO.core.engine import CrossVQAEngine
from DEMO.core.metrics_bridge import load_benchmark_summary, load_examples_manifest
from DEMO.core.registry import CheckpointRegistry, HubRepoStatus
from DEMO.core.settings import DemoSettings


def test_examples_empty_by_default():
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT)
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None)
    items = load_examples_manifest(PROJECT_ROOT, reg.examples_dir, reg.examples_manifest_path)
    assert items == []


def test_benchmark_summary_and_figures_present():
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT)
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None)
    summary = load_benchmark_summary(reg.results_json_path)
    assert summary is not None

    from DEMO.core.metrics_bridge import collect_test_figures, extract_benchmark_tables

    gap_md, main_rows, few_rows = extract_benchmark_tables(summary)
    assert "0.917291" in gap_md
    assert "1.982366" in gap_md
    assert "StratifiedGroupKFold" in gap_md
    assert "1.979849" in gap_md
    assert len(main_rows) == 13  # Z0, B1..B3, B3_2ep, B4..B6, B6_soft, Oracle(B2, B1), M1, M1_hard, Oracle(B5, B4)
    labels = [r[0] for r in main_rows]
    assert "Oracle(B2, B1)" in labels
    assert "Oracle(B5, B4)" in labels
    assert len(few_rows) == 10  # B1/B4 x {1,5,10,25,100}%

    figs = collect_test_figures(reg.figures_dir)
    assert len(figs) == 7


def test_status_banner_rendering_modes():
    from DEMO.ui.theme import format_hub_status_html

    for level, status, msg in (
        ("ok", "OK", "OK — Repository accessible."),
        ("warning", "WARNING", "Warning — Public repo without key."),
        ("error", "ERROR", 'Unable to fetch file. Reason:"Private repo without HF_TOKEN"'),
    ):
        st = HubRepoStatus(
            repo_id="gamusa/crossvqa-checkpoints",
            visibility="private" if level == "error" else "public",
            status=status,
            level=level,
            message=msg,
            token_provided=False,
            token_valid=None,
            token_has_access=level == "ok",
            username=None,
            can_download=level != "error",
            download_token=False,
            checked_at_utc="2026-12-07 00:00:00 UTC",
        )
        rendered = format_hub_status_html(st, {"backbone_repo_id": "HuggingFaceTB/SmolVLM-500M-Base", "device": "cpu"})
        assert status in rendered
        assert f"crossvqa-banner {level}" in rendered


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="gradio not installed in current test env")
def test_gradio_blocks_build_smoke():
    from DEMO.app import build_demo

    fake_api = SimpleNamespace(
        repo_info=lambda *a, **kw: SimpleNamespace(id="gamusa/crossvqa-checkpoints", private=False),
        whoami=lambda *a, **kw: {"name": "gamusa"},
    )
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT, device_override="cpu")
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None, api=fake_api)
    engine = CrossVQAEngine(settings=settings, registry=reg)

    demo = build_demo(engine=engine)
    assert demo is not None


def test_recent_images_mru_dedup_and_cap():
    from PIL import Image
    from DEMO.ui.theme import MAX_RECENT_IMAGES, image_fingerprint, push_recent_image, recent_gallery_items

    assert MAX_RECENT_IMAGES == 5
    imgs = [Image.new("RGB", (16 + i, 16), color=(i * 30, 50, 100)) for i in range(6)]

    history = []
    for img in imgs:
        history = push_recent_image(history, img)

    # Capped at 5; oldest (imgs[0]) evicted; newest (imgs[5]) at index 0
    assert len(history) == 5
    assert history[0]["id"] == image_fingerprint(imgs[5])
    assert history[-1]["id"] == image_fingerprint(imgs[1])

    # Re-accessing imgs[2] promotes it to index 0 without duplicating
    history = push_recent_image(history, imgs[2])
    assert len(history) == 5
    assert history[0]["id"] == image_fingerprint(imgs[2])

    # Clearing active image (None) preserves history
    history_after_clear = push_recent_image(history, None)
    assert len(history_after_clear) == 5

    gallery = recent_gallery_items(history_after_clear)
    assert len(gallery) == 5
    assert gallery[0][1].startswith("#1 (")


def test_recent_images_browser_state_roundtrip():
    import json
    from PIL import Image
    from DEMO.ui.theme import (
        deserialize_recent_images,
        image_fingerprint,
        push_recent_image,
        serialize_recent_images,
    )

    large_img = Image.new("RGB", (1200, 800), color=(20, 90, 160))
    history = push_recent_image([], large_img)
    encoded = serialize_recent_images(history)

    # Must be pure JSON-serializable for gr.BrowserState (localStorage)
    raw_json = json.dumps(encoded)
    assert len(encoded) == 1
    assert encoded[0]["data_url"].startswith("data:image/jpeg;base64,")
    assert encoded[0]["caption"] == "1200x800"
    assert encoded[0]["id"] == image_fingerprint(large_img)

    # Hydrate back and verify downscaled thumbnail & graceful handling of invalid items
    bad_entries = [{"id": "bad1", "data_url": "not-a-valid-data-url"}, "garbage", None]
    restored = deserialize_recent_images(json.loads(raw_json) + bad_entries)
    assert len(restored) == 1
    assert restored[0]["id"] == image_fingerprint(large_img)
    assert restored[0]["caption"] == "1200x800"
    assert max(restored[0]["image"].size) <= 512

    assert deserialize_recent_images(None) == []
    assert deserialize_recent_images({}) == []
