"""
CrossVQA Phase 1 Gradio MVP entrypoint (local Windows/Linux/macOS, Google Colab, & HF Spaces).

Usage:
    python DEMO/app.py
    python DEMO/app.py --host 127.0.0.1 --port 7860 --preload B4
    python DEMO/app.py --share
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# Ensure repository root (or standalone Space root) is on sys.path before importing DEMO.*
_THIS_FILE = Path(__file__).resolve()
_DEMO_DIR = _THIS_FILE.parent
_CANDIDATE_ROOT = _DEMO_DIR.parent if (_DEMO_DIR.parent / "DEMO" / "configs").is_dir() else _DEMO_DIR
if str(_CANDIDATE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CANDIDATE_ROOT))

from DEMO.core.settings import DemoSettings, ensure_safe_hf_env  # noqa: E402

ensure_safe_hf_env()

import gradio as gr  # noqa: E402

from DEMO.core.engine import CrossVQAEngine  # noqa: E402
from DEMO.ui.tab_arena import build_arena_tab  # noqa: E402
from DEMO.ui.tab_benchmarks import build_benchmarks_tab  # noqa: E402
from DEMO.ui.tab_few_shot import build_few_shot_tab  # noqa: E402
from DEMO.ui.tab_single_vqa import build_single_vqa_tab  # noqa: E402
from DEMO.ui.theme import (  # noqa: E402
    CUSTOM_CSS,
    MAX_RECENT_IMAGES,
    build_gradio_theme,
    deserialize_recent_images,
    format_hub_status_html,
    image_fingerprint,
    push_recent_image,
    recent_gallery_items,
    serialize_recent_images,
)


def _get_zero_gpu_wrapper() -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Applies @spaces.GPU on Hugging Face Spaces ZeroGPU and acts as a no-op elsewhere."""
    try:
        import spaces  # type: ignore

        return spaces.GPU
    except Exception:
        return lambda fn: fn


def build_demo(
    engine: Optional[CrossVQAEngine] = None,
    settings: Optional[DemoSettings] = None,
) -> gr.Blocks:
    active_engine = engine or CrossVQAEngine(settings=settings or DemoSettings.from_env())
    gpu_wrap = _get_zero_gpu_wrapper()
    theme = build_gradio_theme()

    blocks_kwargs: dict[str, Any] = {"title": "CrossVQA — Cross-Domain VQA Demo"}
    sig = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" in sig:
        blocks_kwargs["theme"] = theme
    if "css" in sig:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.Markdown(
            "# CrossVQA: Cross-Domain Knowledge Transfer Demo\n"
            "**Source Domain:** Document Images (`DocVQA`) &rarr; **Target Domain:** Natural Scene Images (`TextVQA`) "
            "&nbsp;|&nbsp; **Backbone:** `HuggingFaceTB/SmolVLM-500M-Base`"
        )

        # Runtime HF checkpoint privacy & auth status banner (queried on load & refreshable on demand)
        initial_status = active_engine.get_hub_status(refresh=False)
        hub_banner = gr.HTML(
            value=format_hub_status_html(initial_status, active_engine.status_summary()),
            label="Hugging Face Hub Status",
        )

        with gr.Row():
            token_box = gr.Textbox(
                label="Optional Runtime HF_TOKEN Override (never echoed)",
                placeholder="hf_... (leave blank to use .env / Space Secret / public access)",
                type="password",
                scale=5,
            )
            refresh_btn = gr.Button("Refresh Hub Status", variant="secondary", scale=2)
            preload_btn = gr.Button("Preload Backbone + Default (B4)", variant="secondary", scale=2)

        def _refresh_hub_banner(runtime_token: str = "") -> str:
            tok_arg = runtime_token.strip() if runtime_token and runtime_token.strip() else None
            status = active_engine.get_hub_status(refresh=True, token_override=tok_arg)
            return format_hub_status_html(status, active_engine.status_summary())

        @gpu_wrap
        def _preload_default(runtime_token: str = "", progress=gr.Progress(track_tqdm=True)) -> str:
            tok_arg = runtime_token.strip() if runtime_token and runtime_token.strip() else None
            status = active_engine.get_hub_status(refresh=True, token_override=tok_arg)
            default_key = (
                active_engine.settings.default_model
                if active_engine.settings.default_model in active_engine.registry.models
                else "B4"
            )
            active_engine.warmup(
                [default_key],
                progress_callback=lambda frac, msg: progress(frac, desc=msg),
            )
            return format_hub_status_html(status, active_engine.status_summary())

        refresh_btn.click(fn=_refresh_hub_banner, inputs=[token_box], outputs=[hub_banner])
        preload_btn.click(fn=_preload_default, inputs=[token_box], outputs=[hub_banner])
        demo.load(fn=lambda: _refresh_hub_banner(""), inputs=[], outputs=[hub_banner])

        # Shared per-session image state (retained across tabs) & MRU last-5 recent images
        # BrowserState persists compact thumbnails in browser localStorage across page refreshes.
        shared_image_state = gr.State(None)
        shared_fp_state = gr.State(None)
        recent_images_state = gr.State([])
        recent_images_browser = gr.BrowserState([], storage_key="crossvqa_recent_images_v1")

        with gr.Accordion(f"Recently Accessed Images (Last {MAX_RECENT_IMAGES} — click to reuse in any tab)", open=True):
            with gr.Row():
                recent_gallery = gr.Gallery(
                    value=[],
                    label="Recent Images",
                    show_label=False,
                    columns=MAX_RECENT_IMAGES,
                    rows=1,
                    height=115,
                    object_fit="contain",
                    allow_preview=False,
                    scale=8,
                )
                clear_recent_btn = gr.Button("Clear History", variant="secondary", scale=1)

        with gr.Tabs():
            with gr.Tab("1. Interactive VQA") as tab_single:
                single_img = build_single_vqa_tab(active_engine, gpu_wrap=gpu_wrap, hub_banner=hub_banner)
            with gr.Tab("2. Cross-Domain Arena") as tab_arena:
                arena_img = build_arena_tab(active_engine, gpu_wrap=gpu_wrap, hub_banner=hub_banner)
            with gr.Tab("3. Few-Shot Scaling") as tab_few_shot:
                fs_img = build_few_shot_tab(active_engine, gpu_wrap=gpu_wrap, hub_banner=hub_banner)
            with gr.Tab("4. Thesis Benchmark Dashboard"):
                build_benchmarks_tab(active_engine)

        def _hydrate_recent(stored_items):
            hydrated = deserialize_recent_images(stored_items, max_items=MAX_RECENT_IMAGES)
            return hydrated, recent_gallery_items(hydrated)

        demo.load(
            fn=_hydrate_recent,
            inputs=[recent_images_browser],
            outputs=[recent_images_state, recent_gallery],
        )

        def _on_image_changed(img, current_fp, recent_items):
            new_fp = image_fingerprint(img)
            if new_fp == current_fp:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
            updated_recent = push_recent_image(recent_items, img, max_items=MAX_RECENT_IMAGES)
            return (
                img,
                new_fp,
                updated_recent,
                recent_gallery_items(updated_recent),
                serialize_recent_images(updated_recent, max_items=MAX_RECENT_IMAGES),
            )

        for img_comp in (single_img, arena_img, fs_img):
            img_comp.change(
                fn=_on_image_changed,
                inputs=[img_comp, shared_fp_state, recent_images_state],
                outputs=[
                    shared_image_state,
                    shared_fp_state,
                    recent_images_state,
                    recent_gallery,
                    recent_images_browser,
                ],
            )

        def _sync_tab_image(shared_img, tab_img):
            if image_fingerprint(shared_img) == image_fingerprint(tab_img):
                return gr.skip()
            return shared_img

        tab_single.select(fn=_sync_tab_image, inputs=[shared_image_state, single_img], outputs=[single_img])
        tab_arena.select(fn=_sync_tab_image, inputs=[shared_image_state, arena_img], outputs=[arena_img])
        tab_few_shot.select(fn=_sync_tab_image, inputs=[shared_image_state, fs_img], outputs=[fs_img])

        def _on_select_recent(evt: gr.SelectData, recent_items):
            if not recent_items or evt.index is None or evt.index >= len(recent_items):
                return (
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                )
            chosen_entry = recent_items[evt.index]
            chosen_img = chosen_entry["image"]
            new_fp = image_fingerprint(chosen_img)
            # Promote the existing entry directly so rehydrated thumbnails keep their original id without duplicating
            updated_recent = [
                chosen_entry,
                *[item for idx, item in enumerate(recent_items) if idx != evt.index],
            ][:MAX_RECENT_IMAGES]
            gallery_vals = recent_gallery_items(updated_recent)
            return (
                chosen_img,
                new_fp,
                updated_recent,
                gallery_vals,
                serialize_recent_images(updated_recent, max_items=MAX_RECENT_IMAGES),
                chosen_img,
                chosen_img,
                chosen_img,
            )

        recent_gallery.select(
            fn=_on_select_recent,
            inputs=[recent_images_state],
            outputs=[
                shared_image_state,
                shared_fp_state,
                recent_images_state,
                recent_gallery,
                recent_images_browser,
                single_img,
                arena_img,
                fs_img,
            ],
        )

        def _clear_recent():
            return [], [], []

        clear_recent_btn.click(
            fn=_clear_recent,
            inputs=[],
            outputs=[recent_images_state, recent_gallery, recent_images_browser],
        )

    return demo


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the CrossVQA Phase 1 Gradio MVP.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 in containers/Cloud).")
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (useful on Colab).")
    parser.add_argument("--device", default=None, help="Device override ('cpu', 'cuda', or 'auto').")
    parser.add_argument("--longest-edge", type=int, default=None, help="SmolVLM longest_edge override (e.g. 1024 for faster CPU).")
    parser.add_argument("--preload", nargs="*", default=None, help="Optional adapter keys to preload on startup (e.g. B4 B3).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    settings = DemoSettings.from_env(
        device_override=args.device,
        longest_edge_override=args.longest_edge,
        preload_override=args.preload,
    )
    engine = CrossVQAEngine(settings=settings)
    # Query runtime Hub privacy/credential status before launching
    hub_status = engine.get_hub_status(refresh=True)
    print(f"[CrossVQA DEMO] Hub Status ({hub_status.status}): {hub_status.message}")

    if settings.preload_models:
        print(f"[CrossVQA DEMO] Preloading backbone + adapters: {settings.preload_models}")
        engine.warmup(settings.preload_models)

    demo = build_demo(engine=engine)
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    launch_sig = inspect.signature(demo.launch).parameters
    if "theme" in launch_sig and "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = build_gradio_theme()
    if "css" in launch_sig and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
elif __name__ == "app" or os.environ.get("SPACE_ID"):
    # Hugging Face Spaces entrypoint (`app_file: app.py` -> exposes top-level `demo`)
    demo = build_demo()
