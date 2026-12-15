"""FastAPI application factory with lifespan warmup and optional Gradio mount."""

from __future__ import annotations

import contextlib
import os
from typing import List, Optional, Sequence
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from DEMO.core.engine import CrossVQAEngine
from DEMO.core.settings import DemoSettings, ensure_safe_hf_env
from .routes import build_router

ensure_safe_hf_env()


def create_app(
    engine: Optional[CrossVQAEngine] = None,
    settings: Optional[DemoSettings] = None,
    preload_models: Optional[Sequence[str]] = None,
    mount_gradio: Optional[bool] = None,
    check_hub_on_startup: bool = True,
) -> FastAPI:
    active_settings = settings or DemoSettings.from_env()
    active_engine = engine or CrossVQAEngine(settings=active_settings)
    effective_preload: List[str] = list(
        preload_models if preload_models is not None else active_settings.preload_models
    )
    should_mount_gradio = (
        mount_gradio
        if mount_gradio is not None
        else os.environ.get("CROSSVQA_MOUNT_GRADIO", "").strip().lower() in ("1", "true", "yes")
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        if check_hub_on_startup:
            status = active_engine.get_hub_status(refresh=True)
            print(f"[CrossVQA API] Hub Status ({status.status}): {status.message}")
        if effective_preload:
            print(f"[CrossVQA API] Preloading backbone + adapters: {effective_preload}")
            active_engine.warmup(effective_preload)
        yield

    app = FastAPI(
        title="CrossVQA Inference API",
        description=(
            "REST inference service for CrossVQA (SmolVLM-500M-Base + PEFT LoRA & Dual-LoRA adapters "
            "Z0, B1–B6, B3_2ep, M1, and Few-Shot B1/B4)."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = active_engine

    raw_origins = (os.environ.get("CROSSVQA_CORS_ORIGINS") or "*").strip()
    allow_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(build_router())

    if should_mount_gradio:
        import gradio as gr
        from DEMO.app import build_demo

        demo = build_demo(engine=active_engine)
        app = gr.mount_gradio_app(app, demo, path="/")

    return app
