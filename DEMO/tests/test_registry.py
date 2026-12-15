"""Offline unit tests for DEMO model registry, relative paths, and HF Hub privacy status checker."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DEMO.core.registry import CheckpointRegistry, HubAccessError, check_checkpoint_repo_status
from DEMO.core.settings import DemoSettings


class _FakeHTTPError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


class _FakeHfApi:
    """Simulates public/private HF Hub visibility and valid/invalid/unpermitted tokens."""

    def __init__(
        self,
        is_private: bool,
        valid_tokens: dict[str, str],
        permitted_tokens: set[str],
        network_fail: bool = False,
    ) -> None:
        self.is_private = is_private
        self.valid_tokens = valid_tokens
        self.permitted_tokens = permitted_tokens
        self.network_fail = network_fail

    def repo_info(self, repo_id: str, repo_type: str = "model", token=False, timeout: float = 10.0):
        if self.network_fail:
            raise ConnectionError("Simulated DNS failure")
        if token is False or token is None:
            if self.is_private:
                raise _FakeHTTPError("401 Repository not found", 401)
            return SimpleNamespace(id=repo_id, private=False)
        if token not in self.valid_tokens:
            raise _FakeHTTPError("401 Invalid credentials", 401)
        if self.is_private and token not in self.permitted_tokens:
            raise _FakeHTTPError("403 Forbidden: read access required", 403)
        return SimpleNamespace(id=repo_id, private=self.is_private)

    def whoami(self, token: str):
        if self.network_fail:
            raise ConnectionError("Simulated DNS failure")
        if token not in self.valid_tokens:
            raise _FakeHTTPError("401 Invalid token", 401)
        return {"name": self.valid_tokens[token]}


def test_models_registry_catalog_and_parity():
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT)
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None)

    assert reg.backbone.repo_id == "HuggingFaceTB/SmolVLM-500M-Base"
    assert reg.checkpoint_repo_id == "gamusa/crossvqa-checkpoints"
    assert set(reg.models.keys()) == {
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
        "B1_pct_01",
        "B1_pct_05",
        "B1_pct_10",
        "B1_pct_25",
        "B4_pct_01",
        "B4_pct_05",
        "B4_pct_10",
        "B4_pct_25",
    }
    for key in ("M2", "M3"):
        assert key not in reg.models

    results_data = json.loads((PROJECT_ROOT / "CROSSVQA_RESULTS_TO_DATE.json").read_text(encoding="utf-8"))
    hub_groups = set(results_data["hf_hub"]["groups"].keys())
    hub_prefix = results_data["hf_hub"]["subpath"].rstrip("/") + "/"
    extra_b3_groups = set((results_data["hf_hub"].get("b3_2ep_groups") or {}).keys())
    for spec in reg.list_models():
        if spec.adapter_type == "none":
            assert spec.hf_subpath is None
        elif spec.key == "B3_2ep":
            assert spec.hf_subpath is not None
            assert spec.hf_subpath.startswith("alt_three_splits/ebs64_v2_b3_2ep/smolvlm_500m/")
            if extra_b3_groups:
                rel_b3 = spec.hf_subpath[len("alt_three_splits/ebs64_v2_b3_2ep/smolvlm_500m/") :]
                assert rel_b3 in extra_b3_groups
        else:
            assert spec.hf_subpath is not None
            assert spec.hf_subpath.startswith(hub_prefix)
            rel_group = spec.hf_subpath[len(hub_prefix) :]
            assert rel_group in hub_groups


def test_hub_status_public_repo_warning_and_ok():
    api = _FakeHfApi(is_private=False, valid_tokens={"tok_ok": "gamusa"}, permitted_tokens={"tok_ok"})

    no_key = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token=None, api=api)
    assert no_key.visibility == "public"
    assert no_key.status == "WARNING"
    assert no_key.level == "warning"
    assert no_key.can_download is True
    assert no_key.download_token is False

    bad_key = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token="tok_bad", api=api)
    assert bad_key.visibility == "public"
    assert bad_key.status == "WARNING"
    assert bad_key.can_download is True
    assert bad_key.download_token is False

    good_key = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token="tok_ok", api=api)
    assert good_key.visibility == "public"
    assert good_key.status == "OK"
    assert good_key.level == "ok"
    assert good_key.can_download is True
    assert good_key.download_token == "tok_ok"


def test_hub_status_private_repo_errors_and_ok():
    api = _FakeHfApi(
        is_private=True,
        valid_tokens={"tok_permitted": "gamusa", "tok_other": "other_user"},
        permitted_tokens={"tok_permitted"},
    )

    missing = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token=None, api=api)
    assert missing.visibility == "private"
    assert missing.status == "ERROR"
    assert missing.level == "error"
    assert missing.can_download is False
    assert missing.message.startswith('Unable to fetch file. Reason:"')
    assert "no HF_TOKEN was provided" in missing.message

    invalid = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token="tok_bad", api=api)
    assert invalid.status == "ERROR"
    assert invalid.can_download is False
    assert invalid.message.startswith('Unable to fetch file. Reason:"')
    assert "invalid or expired" in invalid.message

    unpermitted = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token="tok_other", api=api)
    assert unpermitted.status == "ERROR"
    assert unpermitted.can_download is False
    assert unpermitted.message.startswith('Unable to fetch file. Reason:"')
    assert "does not permit access" in unpermitted.message

    permitted = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token="tok_permitted", api=api)
    assert permitted.visibility == "private"
    assert permitted.status == "OK"
    assert permitted.level == "ok"
    assert permitted.can_download is True
    assert permitted.download_token == "tok_permitted"


def test_hub_status_network_error():
    api = _FakeHfApi(is_private=True, valid_tokens={}, permitted_tokens=set(), network_fail=True)
    res = check_checkpoint_repo_status("gamusa/crossvqa-checkpoints", token=None, api=api)
    assert res.status == "ERROR"
    assert res.can_download is False
    assert res.message.startswith('Unable to fetch file. Reason:"')


def test_resolve_adapter_dir_respects_cache_and_hub_access(tmp_path: Path):
    api = _FakeHfApi(is_private=True, valid_tokens={}, permitted_tokens=set())
    settings = DemoSettings.from_env(project_root=PROJECT_ROOT)
    reg = CheckpointRegistry(settings.config_path, PROJECT_ROOT, hf_token=None, api=api)
    reg.cache_dir = tmp_path / "cache"

    assert reg.resolve_adapter_dir("Z0") is None

    with pytest.raises(HubAccessError, match=r'Unable to fetch file\. Reason:"'):
        reg.resolve_adapter_dir("B4", allow_download=True)

    # Pre-populated cache works without hitting Hub
    b4_cache = reg.cache_dir / "B4"
    b4_cache.mkdir(parents=True)
    (b4_cache / "adapter_config.json").write_text("{}", encoding="utf-8")
    (b4_cache / "adapter_model.safetensors").write_bytes(b"stub")
    assert reg.resolve_adapter_dir("B4", allow_download=True) == b4_cache
