"""Offline unit tests for Track A prompt parity, metrics parity, and single-backbone PEFT hot-swapping."""

from __future__ import annotations

import contextlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DEMO.core.engine import CrossVQAEngine
from DEMO.core.metrics_bridge import compute_anls, compute_vqa_accuracy, score_prediction
from DEMO.core.preprocessor import build_prompt, prepare_model_inputs
from DEMO.core.registry import CheckpointRegistry
from DEMO.core.settings import DemoSettings


class _FakeTokenizer:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.eos_token = "<eos>"
        self.padding_side = "right"

    def batch_decode(self, seqs, skip_special_tokens=True):
        return [f"tok_{int(row[0].item())}" for row in seqs]


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.image_token = "<image>"
        self.last_texts = []
        self.last_images = []

    def __call__(self, text, images, padding=True, return_tensors="pt"):
        self.last_texts.append(list(text))
        self.last_images.append(list(images))
        return {
            "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            "pixel_values": torch.ones((1, 1, 3, 8, 8), dtype=torch.float32),
        }


class _FakeBackbone:
    def __init__(self) -> None:
        self.calls = []

    def generate(self, input_ids, max_new_tokens=32, do_sample=False, use_cache=True, **kwargs):
        self.calls.append(("Z0_base", max_new_tokens, do_sample, use_cache))
        out_tok = torch.tensor([[101]], dtype=torch.long)
        return torch.cat([input_ids, out_tok], dim=1)


class _FakePeftWrapper:
    def __init__(self, base_model: _FakeBackbone, initial_adapter: str) -> None:
        self.base_model = base_model
        self.adapters = {initial_adapter: 102}
        self.active_adapter = initial_adapter
        self.disabled = False
        self.load_calls = [initial_adapter]
        self.set_calls = []
        self.disable_calls = 0

    def load_adapter(self, adapter_dir: str, adapter_name: str, is_trainable: bool = False):
        self.load_calls.append(adapter_name)
        self.adapters[adapter_name] = 200 + len(self.adapters)

    def set_adapter(self, adapter_name: str):
        self.active_adapter = adapter_name
        self.set_calls.append(adapter_name)

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled = True
        self.disable_calls += 1
        try:
            yield
        finally:
            self.disabled = False

    def generate(self, input_ids, max_new_tokens=32, do_sample=False, use_cache=True, **kwargs):
        if self.disabled:
            self.base_model.calls.append(("Z0_disabled", max_new_tokens, do_sample, use_cache))
            tok = 101
        else:
            tok = self.adapters[self.active_adapter]
        out_tok = torch.tensor([[tok]], dtype=torch.long)
        return torch.cat([input_ids, out_tok], dim=1)


def test_prompt_and_preprocessing_contract():
    proc = _FakeProcessor()
    q = "What is the invoice number?"
    expected_prompt = "<image>\nQuestion: What is the invoice number?\nAnswer:"
    assert build_prompt(q, image_token=proc.image_token) == expected_prompt

    img = Image.new("RGB", (64, 48), color=(255, 255, 255))
    inputs, size = prepare_model_inputs(proc, img, q)
    assert size == (64, 48)
    assert proc.tokenizer.padding_side == "left"
    assert proc.last_texts[-1] == [expected_prompt]
    assert isinstance(proc.last_images[-1][0], list)  # SmolVLM [[img]] batch convention
    assert "input_ids" in inputs


def test_prompt_parity_with_train_collator():
    if importlib.util.find_spec("polars") is None:
        pytest.skip("TRAIN/src/__init__.py requires polars (optional outside training env)")
    from TRAIN.src.collator import CrossVQADataCollator

    proc = _FakeProcessor()
    collator = CrossVQADataCollator(processor=proc, model_type="smolvlm", include_ocr=False, is_train=False)
    q = "What is the invoice number?"
    collator_prompt = collator._apply_image_placeholder(collator._format_prompt(q))
    assert build_prompt(q, image_token=proc.image_token) == collator_prompt


def test_metrics_scoring():
    pred = "Acme Corp"
    gts = ["acme corp", "Acme Corp", "ACME CORP"]
    res = score_prediction(pred, gts)
    assert res == {"anls": 100.0, "vqa_accuracy": 100.0}
    assert res["anls"] == round(compute_anls(pred, gts) * 100.0, 2)
    assert res["vqa_accuracy"] == round(compute_vqa_accuracy(pred, gts) * 100.0, 2)

    partial = score_prediction("Acme", ["acme corp"])
    assert partial is not None and partial["vqa_accuracy"] == 0.0 and partial["anls"] == 0.0


def test_single_backbone_peft_hotswap_and_compare_isolation(tmp_path: Path):
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT, device_override="cpu")
    fake_api = SimpleNamespace(
        repo_info=lambda *a, **kw: (_ for _ in ()).throw(Exception("401 private")),
        whoami=lambda *a, **kw: (_ for _ in ()).throw(Exception("401")),
    )
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None, api=fake_api)
    reg.cache_dir = tmp_path / "cache"

    # Cache B4 and B1 locally, leaving B2 uncached so we test mixed error handling in compare()
    for key in ("B4", "B1"):
        d = reg.cache_dir / key
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}", encoding="utf-8")
        (d / "adapter_model.safetensors").write_bytes(b"stub")

    backbone_loads = []
    peft_holders = []

    def _fake_bb_loader(repo_id, longest_edge, device, dtype):
        backbone_loads.append((repo_id, longest_edge, device))
        return _FakeBackbone(), _FakeProcessor()

    def _fake_peft_loader(base, adapter_dir, adapter_name):
        wrapper = _FakePeftWrapper(base, adapter_name)
        peft_holders.append(wrapper)
        return wrapper

    engine = CrossVQAEngine(
        settings=settings,
        registry=reg,
        backbone_loader=_fake_bb_loader,
        peft_loader=_fake_peft_loader,
    )
    img = Image.new("RGB", (32, 32), color=(10, 20, 30))

    r_z0 = engine.predict(img, "Read text", model_key="Z0")
    assert r_z0.answer == "tok_101"

    r_b4 = engine.predict(img, "Read text", model_key="B4", ground_truths=["tok_102", "tok_102", "tok_102"])
    assert r_b4.answer == "tok_102"
    assert r_b4.live_metrics == {"anls": 100.0, "vqa_accuracy": 100.0}

    r_b1 = engine.predict(img, "Read text", model_key="B1")
    assert r_b1.answer == "tok_201"

    r_z0_again = engine.predict(img, "Read text", model_key="Z0")
    assert r_z0_again.answer == "tok_101"

    # Backbone loaded strictly once; each adapter loaded once
    assert len(backbone_loads) == 1
    assert len(peft_holders) == 1
    assert peft_holders[0].load_calls == ["B4", "B1"]
    assert peft_holders[0].disable_calls == 1

    # Compare across cached + uncached (blocked) model
    cmp_results = engine.compare(img, "Read text", model_keys=["Z0", "B4", "B2"])
    assert [r.model_key for r in cmp_results] == ["Z0", "B4", "B2"]
    assert cmp_results[0].error is None and cmp_results[0].answer == "tok_101"
    assert cmp_results[1].error is None and cmp_results[1].answer == "tok_102"
    assert cmp_results[2].error is not None and 'Unable to fetch file. Reason:"' in cmp_results[2].error


class _FakeDualLoRAWrapper:
    def __init__(self, initial_key: str, routing_mode: str) -> None:
        self.active_key = initial_key
        self.routing_mode = routing_mode
        self.mode_calls = []
        self.last_routing_outputs = {}

    def set_routing_mode(self, mode: str) -> None:
        self.routing_mode = mode
        self.mode_calls.append(mode)

    def generate(self, input_ids, max_new_tokens=32, do_sample=False, use_cache=True, **kwargs):
        soft_w = torch.tensor([[0.15, 0.85]], dtype=torch.float32)
        app_w = torch.tensor([[0.0, 1.0]], dtype=torch.float32) if self.routing_mode == "hard" else soft_w
        self.last_routing_outputs = {"gate_weights": soft_w, "applied_weights": app_w}
        tok = 301 if self.routing_mode == "soft" else 302
        out_tok = torch.tensor([[tok]], dtype=torch.long)
        return torch.cat([input_ids, out_tok], dim=1)


def test_dual_lora_routing_cache_and_weights(tmp_path: Path):
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT, device_override="cpu")
    fake_api = SimpleNamespace(
        repo_info=lambda *a, **kw: (_ for _ in ()).throw(Exception("401 private")),
        whoami=lambda *a, **kw: (_ for _ in ()).throw(Exception("401")),
    )
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None, api=fake_api)
    reg.cache_dir = tmp_path / "cache"

    m1_dir = reg.cache_dir / "M1"
    m1_dir.mkdir(parents=True)
    (m1_dir / "crossvqa_adapter_config.json").write_text("{}", encoding="utf-8")
    (m1_dir / "dual_lora_weights.safetensors").write_bytes(b"stub")

    # Shared cache_key lets M1_hard reuse M1 weights without duplicate download
    assert reg.is_cached("M1") is True
    assert reg.is_cached("M1_hard") is True

    dual_loads = []

    def _fake_dual_loader(base, adir, mode, key):
        dual_loads.append((adir, mode, key))
        return _FakeDualLoRAWrapper(key, mode)

    engine = CrossVQAEngine(
        settings=settings,
        registry=reg,
        backbone_loader=lambda *a: (_FakeBackbone(), _FakeProcessor()),
        dual_lora_loader=_fake_dual_loader,
    )
    img = Image.new("RGB", (32, 32), color=(40, 50, 60))

    r_m1 = engine.predict(img, "What brand?", model_key="M1")
    assert r_m1.answer == "tok_301"
    assert r_m1.router_weights == {"mode": "soft", "w_doc": 0.15, "w_scene": 0.85, "soft_w_doc": 0.15, "soft_w_scene": 0.85}

    r_m1h = engine.predict(img, "What brand?", model_key="M1_hard")
    assert r_m1h.answer == "tok_302"
    assert r_m1h.router_weights == {"mode": "hard", "w_doc": 0.0, "w_scene": 1.0, "soft_w_doc": 0.15, "soft_w_scene": 0.85}
    assert len(dual_loads) == 1


def test_single_backbone_isolation_between_peft_and_dual_lora(tmp_path: Path):
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT, device_override="cpu")
    fake_api = SimpleNamespace(
        repo_info=lambda *a, **kw: (_ for _ in ()).throw(Exception("401 private")),
        whoami=lambda *a, **kw: (_ for _ in ()).throw(Exception("401")),
    )
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None, api=fake_api)
    reg.cache_dir = tmp_path / "cache"

    b4_dir = reg.cache_dir / "B4"
    b4_dir.mkdir(parents=True)
    (b4_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    (b4_dir / "adapter_model.safetensors").write_bytes(b"stub")

    m1_dir = reg.cache_dir / "M1"
    m1_dir.mkdir(parents=True)
    (m1_dir / "crossvqa_adapter_config.json").write_text("{}", encoding="utf-8")
    (m1_dir / "dual_lora_weights.safetensors").write_bytes(b"stub")

    # 1. Z0 -> M1 hands off unmutated _base_model to _dual_backbone with 1 backbone load
    bb_loads = []

    def _bb_loader(repo_id, longest_edge, device, dtype):
        bb_loads.append(repo_id)
        return _FakeBackbone(), _FakeProcessor()

    engine_handoff = CrossVQAEngine(
        settings=settings,
        registry=reg,
        backbone_loader=_bb_loader,
        peft_loader=lambda base, adir, name: _FakePeftWrapper(base, name),
        dual_lora_loader=lambda base, adir, mode, key: _FakeDualLoRAWrapper(key, mode),
    )
    img = Image.new("RGB", (32, 32), color=(40, 50, 60))
    assert engine_handoff.predict(img, "Q?", model_key="Z0").answer == "tok_101"
    assert engine_handoff.predict(img, "Q?", model_key="M1").answer == "tok_301"
    assert len(bb_loads) == 1
    assert engine_handoff._base_model is None
    assert engine_handoff._dual_backbone is not None
    assert engine_handoff.status_summary()["backbone_loaded"] is True

    # 2. M1 -> B4 releases Dual-LoRA backbone; B4 -> M1 releases PEFT backbone
    assert engine_handoff.predict(img, "Q?", model_key="B4").answer == "tok_102"
    assert engine_handoff._dual_model is None
    assert engine_handoff._dual_backbone is None
    assert engine_handoff._peft_model is not None
    assert "M1" not in engine_handoff.status_summary()["loaded_adapters"]

    assert engine_handoff.predict(img, "Q?", model_key="M1").answer == "tok_301"
    assert engine_handoff._peft_model is None
    assert engine_handoff._base_model is None
    assert engine_handoff._dual_model is not None
    assert "B4" not in engine_handoff.status_summary()["loaded_adapters"]
