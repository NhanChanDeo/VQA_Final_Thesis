"""Shared inference core, Hugging Face Hub status checker, and preprocessing for CrossVQA DEMO."""

from .settings import DemoSettings, ensure_safe_hf_env, resolve_project_root, resolve_rel_path
from .registry import CheckpointRegistry, HubAccessError, HubRepoStatus, ModelSpec, check_checkpoint_repo_status
from .preprocessor import build_prompt, prepare_image, prepare_model_inputs
from .metrics_bridge import compute_anls, compute_vqa_accuracy, load_examples_manifest, score_prediction
from .engine import CrossVQAEngine, InferenceResult

__all__ = [
    "CheckpointRegistry",
    "CrossVQAEngine",
    "DemoSettings",
    "HubAccessError",
    "HubRepoStatus",
    "InferenceResult",
    "ModelSpec",
    "build_prompt",
    "check_checkpoint_repo_status",
    "compute_anls",
    "compute_vqa_accuracy",
    "ensure_safe_hf_env",
    "load_examples_manifest",
    "prepare_image",
    "prepare_model_inputs",
    "resolve_project_root",
    "resolve_rel_path",
    "score_prediction",
]
