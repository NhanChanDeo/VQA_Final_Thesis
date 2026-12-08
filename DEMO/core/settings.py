"""
Runtime settings, relative-path resolution, and environment configuration for CrossVQA DEMO.
Sets USE_TF=0 / TRANSFORMERS_NO_TF=1 early to prevent unnecessary TensorFlow/Keras imports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def ensure_safe_hf_env() -> None:
    """Disables TensorFlow/Keras auto-imports in transformers and suppresses tokenizer warnings."""
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


ensure_safe_hf_env()


def resolve_project_root(start_dir: Optional[Path] = None) -> Path:
    """
    Resolves the repository root containing DEMO/configs/models_registry.yaml, or falls back
    to a standalone DEMO root containing configs/models_registry.yaml (e.g., HF Spaces).
    """
    origin = (start_dir or Path(__file__).resolve()).resolve()
    candidates = [origin] + list(origin.parents)
    for cand in candidates:
        if (cand / "DEMO" / "configs" / "models_registry.yaml").exists():
            return cand
    for cand in candidates:
        if (cand / "configs" / "models_registry.yaml").exists():
            return cand
    return Path(__file__).resolve().parents[2]


def resolve_rel_path(project_root: Path, rel_path: str) -> Path:
    """
    Resolves a workspace-relative path in both monorepo layout (root/DEMO/...)
    and standalone Space layout (root/...).
    """
    rel = Path(rel_path)
    if rel.is_absolute():
        return rel
    direct = project_root / rel
    if direct.exists():
        return direct
    # Standalone deployment: strip leading 'DEMO/' if project_root IS the DEMO directory.
    if rel.parts and rel.parts[0] == "DEMO" and (project_root / "configs" / "models_registry.yaml").exists():
        return project_root / Path(*rel.parts[1:])
    return direct


def load_dotenv_if_present(project_root: Path) -> None:
    """Lightweight .env reader that preserves already-set OS environment variables."""
    for env_candidate in (project_root / ".env", project_root / "DEMO" / ".env"):
        if not env_candidate.is_file():
            continue
        try:
            lines = env_candidate.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val


def resolve_device(requested: Optional[str] = None) -> str:
    """Selects CUDA when available unless explicitly overridden."""
    if requested and requested.strip().lower() != "auto":
        return requested.strip()
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_torch_dtype(device: str):
    """Uses bfloat16 on Ampere+ CUDA, float16 on older CUDA (T4), and float32 on CPU."""
    import torch

    if isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available():
        major = torch.cuda.get_device_capability(0)[0]
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


@dataclass
class DemoSettings:
    project_root: Path
    config_path: Path
    hf_token: Optional[str] = None
    device: str = "cpu"
    longest_edge_override: Optional[int] = None
    preload_models: List[str] = field(default_factory=list)
    default_model: str = "B4"

    @classmethod
    def from_env(
        cls,
        project_root: Optional[Path] = None,
        config_rel_path: str = "DEMO/configs/models_registry.yaml",
        device_override: Optional[str] = None,
        longest_edge_override: Optional[int] = None,
        preload_override: Optional[List[str]] = None,
    ) -> "DemoSettings":
        root = (project_root or resolve_project_root()).resolve()
        load_dotenv_if_present(root)

        cfg_path = resolve_rel_path(root, config_rel_path)
        token = (os.environ.get("HF_TOKEN") or "").strip() or None
        dev = resolve_device(device_override or os.environ.get("CROSSVQA_DEVICE"))

        raw_edge = longest_edge_override
        if raw_edge is None:
            env_edge = (os.environ.get("CROSSVQA_LONGEST_EDGE") or "").strip()
            if env_edge:
                raw_edge = int(env_edge)

        if preload_override is not None:
            preload = [m.strip() for m in preload_override if m.strip()]
        else:
            env_preload = (os.environ.get("CROSSVQA_PRELOAD_MODELS") or "").strip()
            preload = [m.strip() for m in env_preload.split(",") if m.strip()]

        default_model = (os.environ.get("CROSSVQA_DEFAULT_MODEL") or "B4").strip() or "B4"

        return cls(
            project_root=root,
            config_path=cfg_path,
            hf_token=token,
            device=dev,
            longest_edge_override=raw_edge,
            preload_models=preload,
            default_model=default_model,
        )
