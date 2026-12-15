"""Pydantic v2 request and response schemas for the CrossVQA FastAPI service."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


class HubStatusResponse(BaseModel):
    repo_id: str
    visibility: Literal["public", "private", "unknown"]
    status: Literal["OK", "WARNING", "ERROR"]
    level: Literal["ok", "warning", "error"]
    message: str
    token_provided: bool
    token_valid: Optional[bool] = None
    token_has_access: bool
    username: Optional[str] = None
    can_download: bool
    checked_at_utc: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    backbone_repo_id: str
    backbone_loaded: bool
    backbone_cached: bool
    device: str
    dtype: str
    longest_edge: int
    loaded_adapters: List[str]
    cached_adapters: List[str]
    active_model_key: Optional[str] = None
    hub_status: HubStatusResponse


class ModelInfo(BaseModel):
    key: str
    display_name: str
    group: str
    adapter_type: Literal["none", "peft_lora", "dual_lora"]
    few_shot_pct: int
    family: Optional[str] = None
    routing_mode: Literal["soft", "hard"] = "soft"
    description: str
    test_metrics: Dict[str, float] = Field(default_factory=dict)
    is_cached: bool


class ModelListResponse(BaseModel):
    backbone_repo_id: str
    checkpoint_repo_id: str
    count: int
    models: List[ModelInfo]


class PredictResponse(BaseModel):
    model_key: str
    display_name: str
    answer: str
    latency_ms: float
    load_ms: float = 0.0
    tokens_generated: int
    tokens_per_sec: float
    image_size: Tuple[int, int]
    device: str
    dtype: str
    live_metrics: Optional[Dict[str, float]] = None
    router_weights: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class CompareResponse(BaseModel):
    question: str
    count: int
    results: List[PredictResponse]


class PreloadRequest(BaseModel):
    model_keys: List[str] = Field(default_factory=lambda: ["B4"], min_length=1)


class PreloadResponse(BaseModel):
    status: Literal["ok"] = "ok"
    backbone_loaded: bool
    loaded_adapters: List[str]
    cached_adapters: List[str]


class BenchmarkResponse(BaseModel):
    generated_utc: Optional[str] = None
    backbone: Optional[str] = None
    namespace: Optional[str] = None
    seed: Optional[int] = None
    zero_shot_domain_gap: Dict[str, Any] = Field(default_factory=dict)
    evaluation: Dict[str, Any] = Field(default_factory=dict)
