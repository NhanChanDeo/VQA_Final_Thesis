"""FastAPI REST endpoints sharing CrossVQAEngine with the Gradio MVP."""

from __future__ import annotations

import io
from typing import List, Optional
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from DEMO.core.engine import CrossVQAEngine, InferenceResult
from DEMO.core.metrics_bridge import load_benchmark_summary
from DEMO.core.registry import HubAccessError, HubRepoStatus
from DEMO.ui.theme import parse_ground_truths
from .schemas import (
    BenchmarkResponse,
    CompareResponse,
    HealthResponse,
    HubStatusResponse,
    ModelInfo,
    ModelListResponse,
    PredictResponse,
    PreloadRequest,
    PreloadResponse,
)


def _get_engine(request: Request) -> CrossVQAEngine:
    return request.app.state.engine


def _hub_to_schema(status: HubRepoStatus) -> HubStatusResponse:
    return HubStatusResponse(
        repo_id=status.repo_id,
        visibility=status.visibility,
        status=status.status,
        level=status.level,
        message=status.message,
        token_provided=status.token_provided,
        token_valid=status.token_valid,
        token_has_access=status.token_has_access,
        username=status.username,
        can_download=status.can_download,
        checked_at_utc=status.checked_at_utc,
    )


def _result_to_schema(res: InferenceResult) -> PredictResponse:
    return PredictResponse(
        model_key=res.model_key,
        display_name=res.display_name,
        answer=res.answer,
        latency_ms=res.latency_ms,
        load_ms=res.load_ms,
        tokens_generated=res.tokens_generated,
        tokens_per_sec=res.tokens_per_sec,
        image_size=res.image_size,
        device=res.device,
        dtype=res.dtype,
        live_metrics=res.live_metrics,
        router_weights=res.router_weights,
        error=res.error,
    )


async def _read_upload_image(upload: UploadFile) -> Image.Image:
    raw = await upload.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            opened.load()
            return opened.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


def build_router() -> APIRouter:
    router = APIRouter()

    @router.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(
        request: Request,
        refresh_hub: bool = Query(default=False, description="Force a live HF Hub privacy/token probe."),
    ) -> HealthResponse:
        engine = _get_engine(request)
        hub_status = await run_in_threadpool(engine.get_hub_status, refresh_hub)
        summary = engine.status_summary()
        return HealthResponse(
            backbone_repo_id=summary["backbone_repo_id"],
            backbone_loaded=summary["backbone_loaded"],
            backbone_cached=summary["backbone_cached"],
            device=summary["device"],
            dtype=summary["dtype"],
            longest_edge=summary["longest_edge"],
            loaded_adapters=summary["loaded_adapters"],
            cached_adapters=summary["cached_adapters"],
            active_model_key=summary["active_model_key"],
            hub_status=_hub_to_schema(hub_status),
        )

    @router.get("/v1/hub-status", response_model=HubStatusResponse, tags=["system"])
    async def hub_status(
        request: Request,
        refresh: bool = Query(default=True, description="Re-probe Hugging Face Hub visibility & credentials."),
    ) -> HubStatusResponse:
        engine = _get_engine(request)
        status = await run_in_threadpool(engine.get_hub_status, refresh)
        return _hub_to_schema(status)

    @router.get("/v1/models", response_model=ModelListResponse, tags=["models"])
    async def list_models(
        request: Request,
        group: Optional[str] = Query(default=None, description="Optional filter: 'main' or 'few_shot'."),
    ) -> ModelListResponse:
        engine = _get_engine(request)
        if group is not None and group not in ("main", "few_shot"):
            raise HTTPException(status_code=400, detail="Invalid group filter; expected 'main' or 'few_shot'.")
        specs = engine.registry.list_models(group=group)
        items = [
            ModelInfo(
                key=s.key,
                display_name=s.display_name,
                group=s.group,
                adapter_type=s.adapter_type,
                few_shot_pct=s.few_shot_pct,
                family=s.family,
                routing_mode=s.routing_mode,
                description=s.description,
                test_metrics=s.test_metrics,
                is_cached=engine.registry.is_cached(s.key),
            )
            for s in specs
        ]
        return ModelListResponse(
            backbone_repo_id=engine.registry.backbone.repo_id,
            checkpoint_repo_id=engine.registry.checkpoint_repo_id,
            count=len(items),
            models=items,
        )

    @router.post("/v1/preload", response_model=PreloadResponse, tags=["models"])
    async def preload_models(request: Request, payload: PreloadRequest) -> PreloadResponse:
        engine = _get_engine(request)
        for key in payload.model_keys:
            if key not in engine.registry.models:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown model_key '{key}'. Valid keys: {list(engine.registry.models.keys())}",
                )
        try:
            await run_in_threadpool(engine.warmup, payload.model_keys)
        except HubAccessError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        summary = engine.status_summary()
        return PreloadResponse(
            backbone_loaded=summary["backbone_loaded"],
            loaded_adapters=summary["loaded_adapters"],
            cached_adapters=summary["cached_adapters"],
        )

    @router.post("/v1/predict", response_model=PredictResponse, tags=["inference"])
    async def predict(
        request: Request,
        image: UploadFile = File(..., description="Input image file (PNG/JPEG/WEBP)."),
        question: str = Form(..., description="Visual question."),
        model_key: str = Form(default="B4", description="Model/adapter key (e.g. Z0, B1..B5, B4_pct_10)."),
        max_new_tokens: int = Form(default=32, ge=1, le=128),
        ground_truths: Optional[str] = Form(default=None, description="Optional GT answers separated by '|' or ','."),
    ) -> PredictResponse:
        engine = _get_engine(request)
        if model_key not in engine.registry.models:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model_key '{model_key}'. Valid keys: {list(engine.registry.models.keys())}",
            )
        if not question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        pil_img = await _read_upload_image(image)
        gts = parse_ground_truths(ground_truths or "")
        try:
            res = await run_in_threadpool(
                engine.predict,
                image=pil_img,
                question=question,
                model_key=model_key,
                max_new_tokens=max_new_tokens,
                ground_truths=gts,
            )
        except HubAccessError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return _result_to_schema(res)

    @router.post("/v1/compare", response_model=CompareResponse, tags=["inference"])
    async def compare(
        request: Request,
        image: UploadFile = File(..., description="Input image file (PNG/JPEG/WEBP)."),
        question: str = Form(..., description="Visual question."),
        model_keys: str = Form(
            default="Z0,B1,B2,B4,B3",
            description="Comma-separated model keys to compare on the shared backbone.",
        ),
        max_new_tokens: int = Form(default=32, ge=1, le=128),
        ground_truths: Optional[str] = Form(default=None, description="Optional GT answers separated by '|' or ','."),
    ) -> CompareResponse:
        engine = _get_engine(request)
        keys: List[str] = [k.strip() for k in model_keys.split(",") if k.strip()]
        if not keys:
            raise HTTPException(status_code=400, detail="Provide at least one model key in 'model_keys'.")
        unknown = [k for k in keys if k not in engine.registry.models]
        if unknown:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown model_keys {unknown}. Valid keys: {list(engine.registry.models.keys())}",
            )
        if not question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        pil_img = await _read_upload_image(image)
        gts = parse_ground_truths(ground_truths or "")
        results = await run_in_threadpool(
            engine.compare,
            image=pil_img,
            question=question,
            model_keys=keys,
            max_new_tokens=max_new_tokens,
            ground_truths=gts,
        )
        return CompareResponse(
            question=question.strip(),
            count=len(results),
            results=[_result_to_schema(r) for r in results],
        )

    @router.get("/v1/benchmark", response_model=BenchmarkResponse, tags=["benchmark"])
    async def benchmark_summary(request: Request) -> BenchmarkResponse:
        engine = _get_engine(request)
        summary = load_benchmark_summary(engine.registry.results_json_path)
        if summary is None:
            raise HTTPException(
                status_code=404,
                detail=f"Benchmark JSON not found at '{engine.registry.results_json_path.name}'.",
            )
        return BenchmarkResponse(
            generated_utc=summary.get("generated_utc"),
            backbone=summary.get("backbone"),
            namespace=summary.get("namespace"),
            seed=summary.get("seed"),
            zero_shot_domain_gap=summary.get("zero_shot_domain_gap") or {},
            evaluation=summary.get("evaluation") or {},
        )

    return router
