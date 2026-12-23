"""Offline FastAPI TestClient verification tests and HF Space export bundle smoke test."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DEMO.api.main import create_app
from DEMO.core.engine import CrossVQAEngine
from DEMO.core.registry import CheckpointRegistry
from DEMO.core.settings import DemoSettings
from DEMO.tests.test_engine_mock import _FakeBackbone, _FakePeftWrapper, _FakeProcessor
from DEMO.tests.test_registry import _FakeHfApi


def _png_bytes() -> bytes:
    img = Image.new("RGB", (48, 32), color=(20, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_test_app(
    tmp_path: Path,
    is_private: bool = False,
    token: str | None = "tok_ok",
    cache_adapters: tuple[str, ...] = ("B4", "B1"),
):
    api = _FakeHfApi(
        is_private=is_private,
        valid_tokens={"tok_ok": "gamusa"},
        permitted_tokens={"tok_ok"},
    )
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT, device_override="cpu")
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=token, api=api)
    reg.cache_dir = tmp_path / "cache"

    for key in cache_adapters:
        d = reg.cache_dir / key
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        (d / "adapter_model.safetensors").write_bytes(b"stub")

    engine = CrossVQAEngine(
        settings=settings,
        registry=reg,
        backbone_loader=lambda *a: (_FakeBackbone(), _FakeProcessor()),
        peft_loader=lambda base, adir, name: _FakePeftWrapper(base, name),
    )
    return create_app(engine=engine, settings=settings, preload_models=[], mount_gradio=False)


def test_api_health_hub_status_and_models(tmp_path: Path):
    app = _build_test_app(tmp_path, is_private=False, token=None)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["backbone_repo_id"] == "HuggingFaceTB/SmolVLM-500M-Base"
        assert h["hub_status"]["status"] == "WARNING"
        assert "download_token" not in h["hub_status"]

        r_hub = client.get("/v1/hub-status?refresh=true")
        assert r_hub.status_code == 200
        assert r_hub.json()["visibility"] == "public"

        r_models = client.get("/v1/models?group=main")
        assert r_models.status_code == 200
        m = r_models.json()
        assert m["count"] == 11
        assert [x["key"] for x in m["models"]] == [
            "Z0",
            "B1",
            "B2",
            "B3",
            "B3_2ep",
            "B4",
            "B5",
            "B6",
            "B6_soft",
            "M1",
            "M1_hard",
        ]


def test_api_predict_compare_and_error_cases(tmp_path: Path):
    app = _build_test_app(tmp_path, is_private=True, token=None, cache_adapters=("B4",))
    png = _png_bytes()

    with TestClient(app) as client:
        # Cached B4 succeeds even when repo is private without token
        r_ok = client.post(
            "/v1/predict",
            files={"image": ("sample.png", png, "image/png")},
            data={"question": "What color is it?", "model_key": "B4", "ground_truths": "tok_102 | tok_102 | tok_102"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["model_key"] == "B4"
        assert body["answer"] == "tok_102"
        assert body["live_metrics"] == {"anls": 100.0, "vqa_accuracy": 100.0}

        # Uncached B2 on private repo without token returns 503 with exact Reason format
        r_blocked = client.post(
            "/v1/predict",
            files={"image": ("sample.png", png, "image/png")},
            data={"question": "What color?", "model_key": "B2"},
        )
        assert r_blocked.status_code == 503
        assert 'Unable to fetch file. Reason:"' in r_blocked.json()["detail"]

        # Unknown / Future-Work model returns 404
        r_unknown = client.post(
            "/v1/predict",
            files={"image": ("sample.png", png, "image/png")},
            data={"question": "What color?", "model_key": "M2"},
        )
        assert r_unknown.status_code == 404

        # Invalid image bytes returns 400
        r_bad_img = client.post(
            "/v1/predict",
            files={"image": ("bad.png", b"not-an-image", "image/png")},
            data={"question": "What color?", "model_key": "Z0"},
        )
        assert r_bad_img.status_code == 400

        # Compare returns structured list preserving per-model errors
        r_cmp = client.post(
            "/v1/compare",
            files={"image": ("sample.png", png, "image/png")},
            data={"question": "What color?", "model_keys": "Z0,B4,B2"},
        )
        assert r_cmp.status_code == 200
        cmp_body = r_cmp.json()
        assert cmp_body["count"] == 3
        assert [x["model_key"] for x in cmp_body["results"]] == ["Z0", "B4", "B2"]
        assert cmp_body["results"][0]["answer"] == "tok_101"
        assert cmp_body["results"][1]["answer"] == "tok_102"
        assert 'Unable to fetch file. Reason:"' in cmp_body["results"][2]["error"]


def test_api_benchmark_and_hf_space_export(tmp_path: Path):
    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        r_bench = client.get("/v1/benchmark")
        assert r_bench.status_code == 200
        b = r_bench.json()
        assert b["zero_shot_domain_gap"]["proxy_a_distance"] == pytest.approx(1.982366)
        assert b["zero_shot_domain_gap"]["group_proxy_a_distance"] == pytest.approx(1.979849)
        assert len(b["evaluation"]["test"]["main_results"]) == 13

    from DEMO.deploy.export_hf_space import export_space_bundle

    bundle_dir = export_space_bundle(tmp_path / "space_bundle", include_benchmarks=True)
    assert (bundle_dir / "app.py").is_file()
    assert (bundle_dir / "serve_api.py").is_file()
    assert (bundle_dir / "README.md").is_file()
    assert (bundle_dir / "configs" / "models_registry.yaml").is_file()
    assert (bundle_dir / "CROSSVQA_RESULTS_TO_DATE.json").is_file()
    assert len(list((bundle_dir / "EVALUATION" / "ALT_THREE_SPLITS" / "figures" / "test").glob("*.png"))) == 7

    # Standalone Settings resolution works inside exported bundle
    standalone_settings = DemoSettings.from_env(project_root=bundle_dir)
    assert standalone_settings.config_path == bundle_dir / "configs" / "models_registry.yaml"
