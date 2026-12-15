"""
Model catalog loader, Hugging Face Hub privacy/access status checker, and lazy adapter cache.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Union
import yaml

from .settings import ensure_safe_hf_env, resolve_rel_path

ensure_safe_hf_env()


class HubAccessError(RuntimeError):
    """Raised when an uncached checkpoint cannot be fetched from Hugging Face Hub."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    group: str
    adapter_type: Literal["none", "peft_lora", "dual_lora"]
    hf_subpath: Optional[str]
    few_shot_pct: int = 100
    family: Optional[str] = None
    routing_mode: Literal["soft", "hard"] = "soft"
    cache_key: Optional[str] = None
    description: str = ""
    test_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    repo_id: str
    model_type: str
    longest_edge: int = 1536
    max_new_tokens_default: int = 32


@dataclass
class HubRepoStatus:
    repo_id: str
    visibility: Literal["public", "private", "unknown"]
    status: Literal["OK", "WARNING", "ERROR"]
    level: Literal["ok", "warning", "error"]
    message: str
    token_provided: bool
    token_valid: Optional[bool]
    token_has_access: bool
    username: Optional[str]
    can_download: bool
    download_token: Union[str, bool] = field(repr=False)
    checked_at_utc: str


def _http_status_code(exc: Exception) -> Optional[int]:
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "status_code"):
        try:
            return int(resp.status_code)
        except Exception:
            return None
    return None


def _is_network_or_server_error(exc: Exception) -> bool:
    code = _http_status_code(exc)
    if code is not None:
        return code >= 500 or code == 429
    exc_name = type(exc).__name__.lower()
    if any(tok in exc_name for tok in ("connection", "timeout", "offline", "dns", "ssl")):
        return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "connection error",
            "failed to establish a new connection",
            "name resolution",
            "timed out",
            "offline mode",
            "max retries exceeded",
        )
    )


def _call_repo_info(api: Any, repo_id: str, token: Union[str, bool], timeout: float) -> Any:
    try:
        return api.repo_info(repo_id=repo_id, repo_type="model", token=token, timeout=timeout)
    except TypeError:
        return api.repo_info(repo_id=repo_id, repo_type="model", token=token)


def check_checkpoint_repo_status(
    repo_id: str,
    token: Optional[str] = None,
    api: Optional[Any] = None,
    timeout: float = 10.0,
) -> HubRepoStatus:
    """
    Runtime privacy & credential checker for a Hugging Face model checkpoint repo.

    Rules:
    - Public repo + valid API key     -> OK
    - Public repo + no valid API key  -> WARNING (falls back to unauthenticated download)
    - Private repo + valid permitted key -> OK
    - Private repo + missing/invalid/unpermitted key -> ERROR ('Unable to fetch file. Reason:"..."')
    """
    from huggingface_hub import HfApi

    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    clean_token = (token or "").strip() or None
    hf_api = api or HfApi()

    # 1. Unauthenticated probe (token=False ignores any global ~/.cache/huggingface/token)
    public_confirmed = False
    try:
        pub_info = _call_repo_info(hf_api, repo_id=repo_id, token=False, timeout=timeout)
        if not bool(getattr(pub_info, "private", False)):
            public_confirmed = True
    except Exception as pub_exc:
        if _is_network_or_server_error(pub_exc):
            reason = f"Could not reach Hugging Face Hub while probing '{repo_id}': {pub_exc}"
            return HubRepoStatus(
                repo_id=repo_id,
                visibility="unknown",
                status="ERROR",
                level="error",
                message=f'Unable to fetch file. Reason:"{reason}"',
                token_provided=clean_token is not None,
                token_valid=None,
                token_has_access=False,
                username=None,
                can_download=False,
                download_token=False,
                checked_at_utc=checked_at,
            )
        # 401/403/404 from HF means the repo is private, gated, or unavailable anonymously.
        public_confirmed = False

    # 2. Validate supplied API key (if any)
    token_valid: Optional[bool] = None
    token_error: Optional[str] = None
    username: Optional[str] = None

    if clean_token is not None:
        try:
            who = hf_api.whoami(token=clean_token)
            token_valid = True
            if isinstance(who, dict):
                username = who.get("name") or who.get("fullname")
        except Exception as who_exc:
            if _is_network_or_server_error(who_exc):
                reason = f"Could not reach Hugging Face Hub to validate HF_TOKEN: {who_exc}"
                return HubRepoStatus(
                    repo_id=repo_id,
                    visibility="public" if public_confirmed else "unknown",
                    status="ERROR",
                    level="error",
                    message=f'Unable to fetch file. Reason:"{reason}"',
                    token_provided=True,
                    token_valid=None,
                    token_has_access=False,
                    username=None,
                    can_download=False,
                    download_token=False,
                    checked_at_utc=checked_at,
                )
            token_valid = False
            token_error = str(who_exc).splitlines()[0]

    # 3. Apply visibility + credential policy
    if public_confirmed:
        if token_valid is True:
            user_tag = f" (authenticated as '{username}')" if username else ""
            return HubRepoStatus(
                repo_id=repo_id,
                visibility="public",
                status="OK",
                level="ok",
                message=f"OK — Repository '{repo_id}' is public and HF_TOKEN is valid{user_tag}.",
                token_provided=True,
                token_valid=True,
                token_has_access=True,
                username=username,
                can_download=True,
                download_token=clean_token,
                checked_at_utc=checked_at,
            )

        if clean_token is None:
            warn_msg = (
                f"Warning — Repository '{repo_id}' is public, but no HF API key (HF_TOKEN) is provided. "
                "Public downloads are enabled (anonymous HF Hub rate limits may apply)."
            )
        else:
            warn_msg = (
                f"Warning — Repository '{repo_id}' is public, but the provided HF_TOKEN is invalid "
                f"({token_error}). Falling back to unauthenticated public access."
            )
        return HubRepoStatus(
            repo_id=repo_id,
            visibility="public",
            status="WARNING",
            level="warning",
            message=warn_msg,
            token_provided=clean_token is not None,
            token_valid=False if clean_token is not None else None,
            token_has_access=True,
            username=None,
            can_download=True,
            download_token=False,
            checked_at_utc=checked_at,
        )

    # Repo was not publicly accessible -> require valid API key permitting access
    if clean_token is None:
        reason = (
            f"Repository '{repo_id}' is private (or requires authentication) and no HF_TOKEN was provided. "
            "Set HF_TOKEN in .env, environment variables, or Space Secrets."
        )
        return HubRepoStatus(
            repo_id=repo_id,
            visibility="private",
            status="ERROR",
            level="error",
            message=f'Unable to fetch file. Reason:"{reason}"',
            token_provided=False,
            token_valid=None,
            token_has_access=False,
            username=None,
            can_download=False,
            download_token=False,
            checked_at_utc=checked_at,
        )

    if token_valid is False:
        reason = (
            f"Repository '{repo_id}' is private (or requires authentication) and the provided HF_TOKEN "
            f"is invalid or expired ({token_error})."
        )
        return HubRepoStatus(
            repo_id=repo_id,
            visibility="private",
            status="ERROR",
            level="error",
            message=f'Unable to fetch file. Reason:"{reason}"',
            token_provided=True,
            token_valid=False,
            token_has_access=False,
            username=None,
            can_download=False,
            download_token=False,
            checked_at_utc=checked_at,
        )

    # Token is valid; check whether it actually permits access to this private repo
    try:
        auth_info = _call_repo_info(hf_api, repo_id=repo_id, token=clean_token, timeout=timeout)
        vis: Literal["public", "private", "unknown"] = (
            "private" if bool(getattr(auth_info, "private", True)) else "public"
        )
        user_tag = f" as '{username}'" if username else ""
        return HubRepoStatus(
            repo_id=repo_id,
            visibility=vis,
            status="OK",
            level="ok",
            message=f"OK — Repository '{repo_id}' ({vis}) is accessible{user_tag}.",
            token_provided=True,
            token_valid=True,
            token_has_access=True,
            username=username,
            can_download=True,
            download_token=clean_token,
            checked_at_utc=checked_at,
        )
    except Exception as auth_exc:
        if _is_network_or_server_error(auth_exc):
            reason = f"Network or Hub error while accessing '{repo_id}': {auth_exc}"
            vis_err: Literal["public", "private", "unknown"] = "unknown"
        else:
            user_desc = f"'{username}'" if username else "authenticated account"
            code = _http_status_code(auth_exc)
            code_note = f"HTTP {code}: " if code else ""
            reason = (
                f"Repository '{repo_id}' is private (or unavailable) and HF_TOKEN for {user_desc} "
                f"does not permit access ({code_note}{str(auth_exc).splitlines()[0]})."
            )
            vis_err = "private"
        return HubRepoStatus(
            repo_id=repo_id,
            visibility=vis_err,
            status="ERROR",
            level="error",
            message=f'Unable to fetch file. Reason:"{reason}"',
            token_provided=True,
            token_valid=True,
            token_has_access=False,
            username=username,
            can_download=False,
            download_token=False,
            checked_at_utc=checked_at,
        )


def _has_cached_peft_files(adapter_dir: Path) -> bool:
    if not (adapter_dir / "adapter_config.json").is_file():
        return False
    return (
        (adapter_dir / "adapter_model.safetensors").is_file()
        or (adapter_dir / "adapter_model.bin").is_file()
    )


def _has_cached_dual_lora_files(adapter_dir: Path) -> bool:
    return (
        (adapter_dir / "dual_lora_weights.safetensors").is_file()
        and (adapter_dir / "crossvqa_adapter_config.json").is_file()
    )


def _has_cached_adapter_files(adapter_dir: Path, adapter_type: str) -> bool:
    if adapter_type == "dual_lora":
        return _has_cached_dual_lora_files(adapter_dir)
    return _has_cached_peft_files(adapter_dir)


class CheckpointRegistry:
    """Loads DEMO/configs/models_registry.yaml and resolves cached/HF Hub adapters."""

    def __init__(
        self,
        config_path: Path,
        project_root: Path,
        hf_token: Optional[str] = None,
        api: Optional[Any] = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.project_root = Path(project_root)
        self.hf_token = (hf_token or "").strip() or None
        self._api = api
        self.last_hub_status: Optional[HubRepoStatus] = None

        raw = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
        bb = raw["backbone"]
        self.backbone = BackboneSpec(
            key=str(bb["key"]),
            repo_id=str(bb["repo_id"]),
            model_type=str(bb["model_type"]),
            longest_edge=int(bb.get("longest_edge", 1536)),
            max_new_tokens_default=int(bb.get("max_new_tokens_default", 32)),
        )

        hub = raw["hub"]
        self.checkpoint_repo_id: str = str(hub["checkpoint_repo_id"])
        self.namespace: str = str(hub.get("namespace", "ebs64_v2"))
        self.seed: int = int(hub.get("seed", 42))

        paths = raw["paths"]
        self.cache_dir: Path = resolve_rel_path(self.project_root, paths["cache_dir"])
        self.results_json_path: Path = resolve_rel_path(self.project_root, paths["results_json"])
        self.figures_dir: Path = resolve_rel_path(self.project_root, paths["figures_dir"])
        self.examples_dir: Path = resolve_rel_path(self.project_root, paths["examples_dir"])
        self.examples_manifest_path: Path = resolve_rel_path(self.project_root, paths["examples_manifest"])

        self.models: Dict[str, ModelSpec] = {}
        for key, item in raw["models"].items():
            self.models[str(key)] = ModelSpec(
                key=str(key),
                display_name=str(item["display_name"]),
                group=str(item.get("group", "main")),
                adapter_type=item.get("adapter_type", "peft_lora"),
                hf_subpath=item.get("hf_subpath"),
                few_shot_pct=int(item.get("few_shot_pct", 100)),
                family=item.get("family"),
                routing_mode=str(item.get("routing_mode", "soft")),
                cache_key=item.get("cache_key"),
                description=str(item.get("description", "")),
                test_metrics=dict(item.get("test_metrics") or {}),
            )

    def list_models(self, group: Optional[str] = None) -> List[ModelSpec]:
        specs = list(self.models.values())
        if group is not None:
            specs = [m for m in specs if m.group == group]
        return specs

    def get_model(self, model_key: str) -> ModelSpec:
        if model_key not in self.models:
            raise KeyError(f"Unknown model key '{model_key}'. Valid keys: {list(self.models.keys())}")
        return self.models[model_key]

    def _adapter_cache_dir(self, spec: ModelSpec) -> Path:
        return self.cache_dir / (spec.cache_key or spec.key)

    def is_cached(self, model_key: str) -> bool:
        spec = self.get_model(model_key)
        if spec.adapter_type == "none":
            return True
        return _has_cached_adapter_files(self._adapter_cache_dir(spec), spec.adapter_type)

    def refresh_hub_status(self, token_override: Optional[str] = None) -> HubRepoStatus:
        if token_override is not None:
            self.hf_token = token_override.strip() or None
        self.last_hub_status = check_checkpoint_repo_status(
            repo_id=self.checkpoint_repo_id,
            token=self.hf_token,
            api=self._api,
        )
        return self.last_hub_status

    def resolve_adapter_dir(
        self,
        model_key: str,
        allow_download: bool = True,
        force_refresh_status: bool = True,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> Optional[Path]:
        spec = self.get_model(model_key)
        if spec.adapter_type == "none" or not spec.hf_subpath:
            return None

        local_dir = self._adapter_cache_dir(spec)
        if _has_cached_adapter_files(local_dir, spec.adapter_type):
            if progress_callback:
                progress_callback(0.75, f"Using locally cached adapter '{model_key}'.")
            return local_dir

        if not allow_download:
            raise FileNotFoundError(
                f"Adapter '{model_key}' is not cached at '{local_dir}' and downloads are disabled."
            )

        if progress_callback:
            progress_callback(0.60, f"Checking Hugging Face Hub access for '{model_key}'...")
        status = (
            self.refresh_hub_status()
            if (force_refresh_status or self.last_hub_status is None)
            else self.last_hub_status
        )
        if not status.can_download:
            raise HubAccessError(status.message)

        from huggingface_hub import snapshot_download

        prefix = spec.hf_subpath.strip("/")
        if progress_callback:
            progress_callback(
                0.68,
                f"Downloading adapter '{model_key}' (~36.6 MB) from {self.checkpoint_repo_id}...",
            )
        try:
            dl_root = Path(
                snapshot_download(
                    repo_id=self.checkpoint_repo_id,
                    repo_type="model",
                    allow_patterns=f"{prefix}/**",
                    token=status.download_token,
                )
            )
        except Exception as exc:
            raise HubAccessError(
                f'Unable to fetch file. Reason:"Download from \'{self.checkpoint_repo_id}/{prefix}\' failed: {exc}"'
            ) from exc

        src_dir = dl_root / prefix
        if not _has_cached_adapter_files(src_dir, spec.adapter_type):
            raise HubAccessError(
                f'Unable to fetch file. Reason:"Checkpoint subpath \'{prefix}\' in \'{self.checkpoint_repo_id}\' is missing adapter files."'
            )

        local_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, local_dir, dirs_exist_ok=True)
        return local_dir
