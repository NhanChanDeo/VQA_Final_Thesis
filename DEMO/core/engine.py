"""
Thread-safe single-backbone VLM inference engine with PEFT LoRA hot-swapping & Dual-LoRA isolation.
Loads HuggingFaceTB/SmolVLM-500M-Base once at a time and switches between Z0 (disabled adapters),
PEFT LoRA adapters (B1-B5, B3_2ep, Few-Shot B1/B4 1%-25%), and Dual-LoRA bundles (B6, B6_soft, M1, M1_hard).
"""

from __future__ import annotations

import contextlib
import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union
from PIL import Image
import torch

from .metrics_bridge import score_prediction
from .preprocessor import prepare_model_inputs
from .registry import CheckpointRegistry, HubRepoStatus
from .settings import DemoSettings, ensure_safe_hf_env, resolve_torch_dtype

ensure_safe_hf_env()


@dataclass
class InferenceResult:
    model_key: str
    display_name: str
    answer: str
    latency_ms: float
    tokens_generated: int
    tokens_per_sec: float
    image_size: tuple[int, int]
    device: str
    dtype: str
    load_ms: float = 0.0
    live_metrics: Optional[Dict[str, float]] = None
    router_weights: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def _disable_incompatible_peft_torchao() -> None:
    """Prevents PEFT import crashes when an incompatible system torchao is present."""
    try:
        import peft.import_utils as peft_import_utils

        peft_import_utils.is_torchao_available()
    except ImportError:
        import peft.import_utils as peft_import_utils

        peft_import_utils.is_torchao_available = lambda: False
        try:
            import peft.tuners.lora.torchao as peft_lora_torchao

            peft_lora_torchao.is_torchao_available = lambda: False
        except Exception:
            pass
    except Exception:
        pass


class CrossVQAEngine:
    """Manages one shared SmolVLM-500M-Base instance and hot-swappable PEFT LoRA adapters."""

    def __init__(
        self,
        settings: Optional[DemoSettings] = None,
        registry: Optional[CheckpointRegistry] = None,
        backbone_loader: Optional[Callable[[str, int, str, Any], tuple[Any, Any]]] = None,
        peft_loader: Optional[Callable[[Any, Path, str], Any]] = None,
        dual_lora_loader: Optional[Callable[[Any, Path, str, str], Any]] = None,
    ) -> None:
        self.settings = settings or DemoSettings.from_env()
        self.registry = registry or CheckpointRegistry(
            config_path=self.settings.config_path,
            project_root=self.settings.project_root,
            hf_token=self.settings.hf_token,
        )
        self._backbone_loader = backbone_loader
        self._peft_loader = peft_loader
        self._dual_lora_loader = dual_lora_loader
        self._infer_lock = threading.Lock()

        self._processor: Any = None
        self._base_model: Any = None
        self._peft_model: Any = None
        self._dual_backbone: Any = None
        self._dual_model: Any = None
        self._dual_loaded_cache_key: Optional[str] = None
        self._loaded_adapters: set[str] = set()
        self._peft_adapter_order: List[str] = []
        self._max_peft_adapters_in_memory: int = 4
        self._active_model_key: Optional[str] = None
        self._dtype = resolve_torch_dtype(self.settings.device)

    @property
    def longest_edge(self) -> int:
        if self.settings.longest_edge_override is not None:
            return int(self.settings.longest_edge_override)
        return int(self.registry.backbone.longest_edge)

    def get_hub_status(
        self,
        refresh: bool = False,
        token_override: Optional[str] = None,
    ) -> HubRepoStatus:
        if refresh or token_override is not None or self.registry.last_hub_status is None:
            return self.registry.refresh_hub_status(token_override=token_override)
        return self.registry.last_hub_status

    def _is_backbone_cached(self, repo_id: str) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(repo_id=repo_id, filename="config.json")
            return isinstance(cached, str) and Path(cached).is_file()
        except Exception:
            return False

    def _ensure_backbone_files_cached(
        self,
        repo_id: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        if not self._is_backbone_cached(repo_id):
            from huggingface_hub import snapshot_download

            if progress_callback:
                progress_callback(
                    0.15,
                    f"Downloading base backbone '{repo_id}' (~1 GB, first run only)...",
                )
            snapshot_download(repo_id=repo_id, token=self.registry.hf_token)

    def _default_load_processor(
        self,
        repo_id: str,
        longest_edge: int,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ):
        from transformers import AutoProcessor

        self._ensure_backbone_files_cached(repo_id, progress_callback=progress_callback)
        return AutoProcessor.from_pretrained(repo_id, size={"longest_edge": int(longest_edge)})

    def _default_load_backbone(
        self,
        repo_id: str,
        longest_edge: int,
        device: str,
        dtype: Any,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ):
        try:
            from transformers import AutoModelForImageTextToText as AutoVLMModel
        except ImportError:
            from transformers import AutoModelForVision2Seq as AutoVLMModel

        self._ensure_backbone_files_cached(repo_id, progress_callback=progress_callback)
        processor = self._processor
        if processor is None:
            processor = self._default_load_processor(
                repo_id,
                longest_edge,
                progress_callback=progress_callback,
            )

        if progress_callback:
            dtype_lbl = str(dtype).replace("torch.", "")
            progress_callback(0.42, f"Loading '{repo_id}' into memory ({device} / {dtype_lbl})...")

        model = AutoVLMModel.from_pretrained(
            repo_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        model.eval()
        return model, processor

    def _call_backbone_loader(
        self,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ):
        loader = self._backbone_loader or self._default_load_backbone
        try:
            return loader(
                self.registry.backbone.repo_id,
                self.longest_edge,
                self.settings.device,
                self._dtype,
                progress_callback,
            )
        except TypeError:
            # Support 4-arg custom loaders in unit tests
            return loader(
                self.registry.backbone.repo_id,
                self.longest_edge,
                self.settings.device,
                self._dtype,
            )

    def _release_peft_backbone(self) -> None:
        """Releases the PEFT/base backbone before loading an isolated Dual-LoRA backbone."""
        if self._peft_model is None and self._base_model is None:
            return
        self._peft_model = None
        self._base_model = None
        self._loaded_adapters = {
            k for k in self._loaded_adapters if self.registry.get_model(k).adapter_type == "dual_lora"
        }
        self._peft_adapter_order.clear()
        if self._active_model_key is not None and self.registry.get_model(self._active_model_key).adapter_type != "dual_lora":
            self._active_model_key = None
        gc.collect()
        if str(self.settings.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _release_dual_backbone(self) -> None:
        """Releases the Dual-LoRA model and backbone before loading a PEFT/base backbone."""
        if self._dual_model is None and self._dual_backbone is None:
            return
        hook = getattr(self._dual_model, "_hook_handle", None)
        if hook is not None and hasattr(hook, "remove"):
            try:
                hook.remove()
            except Exception:
                pass
        self._dual_model = None
        self._dual_backbone = None
        self._dual_loaded_cache_key = None
        self._loaded_adapters = {
            k for k in self._loaded_adapters if self.registry.get_model(k).adapter_type != "dual_lora"
        }
        if self._active_model_key is not None and self.registry.get_model(self._active_model_key).adapter_type == "dual_lora":
            self._active_model_key = None
        gc.collect()
        if str(self.settings.device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_processor(
        self,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        if self._processor is not None:
            return
        if self._backbone_loader is not None:
            self.load_backbone(progress_callback=progress_callback)
            return
        self._processor = self._default_load_processor(
            self.registry.backbone.repo_id,
            self.longest_edge,
            progress_callback=progress_callback,
        )

    def load_backbone(
        self,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        if self._base_model is not None and self._processor is not None:
            return
        if self._dual_model is not None or self._dual_backbone is not None:
            self._release_dual_backbone()
        model, processor = self._call_backbone_loader(progress_callback=progress_callback)
        self._base_model = model
        if self._processor is None:
            self._processor = processor

    def _mount_peft_adapter(self, model_key: str, adapter_dir: Path) -> None:
        if self._peft_loader is not None:
            if self._peft_model is None:
                self._peft_model = self._peft_loader(self._base_model, adapter_dir, model_key)
            elif model_key not in self._loaded_adapters:
                self._peft_model.load_adapter(str(adapter_dir), adapter_name=model_key, is_trainable=False)
            self._loaded_adapters.add(model_key)
            return

        _disable_incompatible_peft_torchao()
        from peft import PeftModel

        if self._peft_model is None:
            self._peft_model = PeftModel.from_pretrained(
                self._base_model,
                str(adapter_dir),
                adapter_name=model_key,
                is_trainable=False,
            )
            self._peft_model.eval()
        elif model_key not in self._loaded_adapters:
            while (
                len(self._peft_adapter_order) >= self._max_peft_adapters_in_memory
                and hasattr(self._peft_model, "delete_adapter")
            ):
                oldest = self._peft_adapter_order.pop(0)
                if oldest in self._loaded_adapters:
                    try:
                        self._peft_model.delete_adapter(oldest)
                    except Exception:
                        pass
                    self._loaded_adapters.discard(oldest)
            gc.collect()
            if str(self.settings.device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._peft_model.load_adapter(str(adapter_dir), adapter_name=model_key, is_trainable=False)
        if model_key in self._peft_adapter_order:
            self._peft_adapter_order.remove(model_key)
        self._peft_adapter_order.append(model_key)
        self._loaded_adapters.add(model_key)

    def _ensure_dual_backbone(
        self,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        if self._dual_backbone is not None:
            return
        if self._peft_model is None and self._base_model is not None:
            # Reuse the unmutated base backbone instead of allocating a second copy.
            self._dual_backbone = self._base_model
            self._base_model = None
            return
        self._release_peft_backbone()
        dual_bb, dual_proc = self._call_backbone_loader(progress_callback=progress_callback)
        self._dual_backbone = dual_bb
        if self._processor is None:
            self._processor = dual_proc

    def _mount_dual_lora_adapter(
        self,
        model_key: str,
        adapter_dir: Path,
        routing_mode: str,
        cache_key: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        self._ensure_dual_backbone(progress_callback=progress_callback)
        if self._dual_lora_loader is not None:
            self._dual_model = self._dual_lora_loader(self._dual_backbone, adapter_dir, routing_mode, model_key)
            if hasattr(self._dual_model, "set_routing_mode"):
                self._dual_model.set_routing_mode(routing_mode)
            self._dual_loaded_cache_key = cache_key
            self._loaded_adapters.add(model_key)
            return

        import importlib.util
        import json

        try:
            from TRAIN.src.adapters import CrossVQADualAdapterModel
        except Exception:
            adapters_p = self.settings.project_root / "TRAIN" / "src" / "adapters.py"
            spec_mod = importlib.util.spec_from_file_location("_crossvqa_adapters", adapters_p)
            assert spec_mod is not None and spec_mod.loader is not None
            mod = importlib.util.module_from_spec(spec_mod)
            spec_mod.loader.exec_module(mod)
            CrossVQADualAdapterModel = mod.CrossVQADualAdapterModel

        cfg = json.loads((adapter_dir / "crossvqa_adapter_config.json").read_text(encoding="utf-8"))
        if self._dual_model is None:
            self._dual_model = CrossVQADualAdapterModel(
                backbone=self._dual_backbone,
                target_modules=cfg.get("target_modules"),
                lora_r=int(cfg.get("lora_r", 16)),
                lora_alpha=int(cfg.get("lora_alpha", 32)),
                lora_dropout=float(cfg.get("lora_dropout", 0.05)),
                router_in_dim=cfg.get("router_in_dim"),
                router_hidden_dim=int(cfg.get("router_hidden_dim", 256)),
                tau=float(cfg.get("tau", 1.0)),
                align_adapter_rank=int(cfg.get("align_adapter_rank", 0)),
                projector_module_name=cfg.get("projector_name"),
            )
            self._dual_model.eval()
        if self._dual_loaded_cache_key != cache_key:
            self._dual_model.load_pretrained(str(adapter_dir), strict_router=True)
            self._dual_model.eval()
            self._dual_loaded_cache_key = cache_key
        self._dual_model.set_routing_mode(routing_mode)
        self._loaded_adapters.add(model_key)

    def warmup(
        self,
        model_keys: Optional[Sequence[str]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> None:
        with self._infer_lock:
            keys = list(model_keys or [])
            if not keys:
                self.load_backbone(progress_callback=progress_callback)
            else:
                for key in keys:
                    with self._activated_model(key, progress_callback=progress_callback):
                        pass
            if progress_callback:
                progress_callback(1.0, "Backbone & adapters ready.")

    @contextlib.contextmanager
    def _activated_model(
        self,
        model_key: str,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Iterator[Any]:
        spec = self.registry.get_model(model_key)

        if spec.adapter_type == "dual_lora":
            self.load_processor(progress_callback=progress_callback)
            cache_key = spec.cache_key or spec.key
            if self._dual_model is not None and self._dual_loaded_cache_key == cache_key:
                if hasattr(self._dual_model, "set_routing_mode"):
                    self._dual_model.set_routing_mode(spec.routing_mode)
                self._loaded_adapters.add(model_key)
                self._active_model_key = model_key
                yield self._dual_model
                return
            adapter_dir = self.registry.resolve_adapter_dir(
                model_key,
                progress_callback=progress_callback,
            )
            assert adapter_dir is not None
            if progress_callback:
                progress_callback(0.80, f"Mounting Dual-LoRA adapter '{model_key}' ({spec.routing_mode})...")
            self._mount_dual_lora_adapter(
                model_key,
                adapter_dir,
                spec.routing_mode,
                cache_key,
                progress_callback=progress_callback,
            )
            self._active_model_key = model_key
            yield self._dual_model
            return

        self.load_backbone(progress_callback=progress_callback)

        if spec.adapter_type == "none":
            self._active_model_key = model_key
            if self._peft_model is not None and hasattr(self._peft_model, "disable_adapter"):
                with self._peft_model.disable_adapter():
                    yield self._peft_model
            else:
                yield self._base_model
            return

        if model_key in self._loaded_adapters:
            if hasattr(self._peft_model, "set_adapter"):
                self._peft_model.set_adapter(model_key)
            self._active_model_key = model_key
            yield self._peft_model
            return

        adapter_dir = self.registry.resolve_adapter_dir(
            model_key,
            progress_callback=progress_callback,
        )
        assert adapter_dir is not None
        if progress_callback:
            progress_callback(0.80, f"Mounting PEFT adapter '{model_key}'...")
        self._mount_peft_adapter(model_key, adapter_dir)
        if hasattr(self._peft_model, "set_adapter"):
            self._peft_model.set_adapter(model_key)
        self._active_model_key = model_key
        yield self._peft_model

    def _move_inputs_to_device(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        moved: Dict[str, Any] = {}
        dev = self.settings.device
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    moved[k] = v.to(device=dev, dtype=self._dtype)
                else:
                    moved[k] = v.to(device=dev)
            else:
                moved[k] = v
        return moved

    def _predict_unlocked(
        self,
        image: Union[Image.Image, str, Path],
        question: str,
        model_key: str,
        max_new_tokens: Optional[int] = None,
        ground_truths: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> InferenceResult:
        spec = self.registry.get_model(model_key)
        tok_limit = int(max_new_tokens or self.registry.backbone.max_new_tokens_default)
        t_load_start = time.perf_counter()

        with self._activated_model(model_key, progress_callback=progress_callback) as active_model:
            load_ms = (time.perf_counter() - t_load_start) * 1000.0
            if progress_callback:
                progress_callback(0.88, f"Running inference on '{model_key}' ({self.settings.device})...")
            t_infer_start = time.perf_counter()
            inputs, img_size = prepare_model_inputs(self._processor, image, question)
            model_inputs = self._move_inputs_to_device(inputs)

            with torch.inference_mode():
                generated_ids = active_model.generate(
                    **model_inputs,
                    max_new_tokens=tok_limit,
                    do_sample=False,
                    use_cache=True,
                )
            elapsed_ms = (time.perf_counter() - t_infer_start) * 1000.0

        router_weights: Optional[Dict[str, Any]] = None
        last_routing = getattr(active_model, "last_routing_outputs", None)
        if spec.adapter_type == "dual_lora" and isinstance(last_routing, dict):
            app_w = last_routing.get("applied_weights")
            soft_w = last_routing.get("gate_weights")
            if isinstance(app_w, torch.Tensor) and app_w.numel() >= 2:
                app_vals = app_w[0].detach().float().cpu().tolist()
                router_weights = {
                    "mode": spec.routing_mode,
                    "w_doc": round(float(app_vals[0]), 4),
                    "w_scene": round(float(app_vals[1]), 4),
                }
                if isinstance(soft_w, torch.Tensor) and soft_w.numel() >= 2:
                    soft_vals = soft_w[0].detach().float().cpu().tolist()
                    router_weights["soft_w_doc"] = round(float(soft_vals[0]), 4)
                    router_weights["soft_w_scene"] = round(float(soft_vals[1]), 4)

        input_len = int(model_inputs["input_ids"].shape[1])
        gen_tokens = generated_ids[:, input_len:]
        num_tokens = int(gen_tokens.shape[1]) if gen_tokens.dim() == 2 else 0

        tokenizer = getattr(self._processor, "tokenizer", self._processor)
        decoded = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        answer = decoded[0].strip() if decoded else ""
        tps = (num_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        if progress_callback:
            progress_callback(1.0, "Done.")

        return InferenceResult(
            model_key=model_key,
            display_name=spec.display_name,
            answer=answer,
            latency_ms=round(elapsed_ms, 1),
            tokens_generated=num_tokens,
            tokens_per_sec=round(tps, 2),
            image_size=img_size,
            device=self.settings.device,
            dtype=str(self._dtype).replace("torch.", ""),
            load_ms=round(load_ms, 1),
            live_metrics=score_prediction(answer, ground_truths),
            router_weights=router_weights,
        )

    def predict(
        self,
        image: Union[Image.Image, str, Path],
        question: str,
        model_key: str = "B4",
        max_new_tokens: Optional[int] = None,
        ground_truths: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> InferenceResult:
        with self._infer_lock:
            return self._predict_unlocked(
                image=image,
                question=question,
                model_key=model_key,
                max_new_tokens=max_new_tokens,
                ground_truths=ground_truths,
                progress_callback=progress_callback,
            )

    def compare(
        self,
        image: Union[Image.Image, str, Path],
        question: str,
        model_keys: Sequence[str],
        max_new_tokens: Optional[int] = None,
        ground_truths: Optional[List[str]] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> List[InferenceResult]:
        results: List[InferenceResult] = []
        total = max(len(model_keys), 1)
        with self._infer_lock:
            for idx, key in enumerate(model_keys):
                spec = self.registry.get_model(key)

                def _sub_progress(frac: float, msg: str, _idx=idx, _key=key) -> None:
                    if progress_callback:
                        overall = (_idx + min(max(frac, 0.0), 1.0)) / total
                        progress_callback(overall, f"[{_idx + 1}/{total} {_key}] {msg}")

                try:
                    res = self._predict_unlocked(
                        image=image,
                        question=question,
                        model_key=key,
                        max_new_tokens=max_new_tokens,
                        ground_truths=ground_truths,
                        progress_callback=_sub_progress,
                    )
                except Exception as exc:
                    res = InferenceResult(
                        model_key=key,
                        display_name=spec.display_name,
                        answer="",
                        latency_ms=0.0,
                        tokens_generated=0,
                        tokens_per_sec=0.0,
                        image_size=(0, 0),
                        device=self.settings.device,
                        dtype=str(self._dtype).replace("torch.", ""),
                        error=str(exc),
                    )
                results.append(res)
        if progress_callback:
            progress_callback(1.0, "Comparison complete.")
        return results

    def status_summary(self) -> Dict[str, Any]:
        cached = [
            k for k, m in self.registry.models.items() if m.adapter_type != "none" and self.registry.is_cached(k)
        ]
        total_adapters = sum(1 for m in self.registry.models.values() if m.adapter_type != "none")
        return {
            "backbone_repo_id": self.registry.backbone.repo_id,
            "backbone_loaded": (self._base_model is not None) or (self._dual_backbone is not None),
            "backbone_cached": self._is_backbone_cached(self.registry.backbone.repo_id),
            "device": self.settings.device,
            "dtype": str(self._dtype).replace("torch.", ""),
            "longest_edge": self.longest_edge,
            "loaded_adapters": sorted(self._loaded_adapters),
            "cached_adapters": cached,
            "total_adapters": total_adapters,
            "active_model_key": self._active_model_key,
        }
