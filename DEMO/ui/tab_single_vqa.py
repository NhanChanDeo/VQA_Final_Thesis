"""
Tab 1: Interactive Single-Model VQA with curated example gallery (empty by default).
"""

from __future__ import annotations

import html
from typing import Any, Callable, Dict, List, Optional
import gradio as gr

from DEMO.core.engine import CrossVQAEngine
from DEMO.core.metrics_bridge import load_examples_manifest
from DEMO.core.registry import HubAccessError
from .theme import format_hub_status_html, format_model_choices, format_model_card_md, parse_ground_truths


def build_single_vqa_tab(
    engine: CrossVQAEngine,
    gpu_wrap: Callable[[Callable[..., Any]], Callable[..., Any]],
    hub_banner: gr.HTML,
) -> gr.Image:
    all_specs = engine.registry.list_models()
    model_choices = format_model_choices(all_specs)
    default_key = engine.settings.default_model if engine.settings.default_model in engine.registry.models else "B4"

    examples: List[Dict[str, Any]] = load_examples_manifest(
        project_root=engine.settings.project_root,
        examples_dir=engine.registry.examples_dir,
        manifest_path=engine.registry.examples_manifest_path,
    )

    gr.Markdown(
        "Upload any document scan or natural scene photo, enter a visual question, and run inference on "
        "the shared `SmolVLM-500M-Base` backbone with hot-swapped PEFT LoRA adapters."
    )

    with gr.Row():
        with gr.Column(scale=5):
            image_input = gr.Image(label="Input Image (Document or Scene)", type="pil", format="png", height=360)
            question_input = gr.Textbox(
                label="Question",
                placeholder="e.g., What is the total invoice amount? / What brand is written on the bottle?",
                lines=2,
            )
            model_dropdown = gr.Dropdown(
                label="Model / Adapter Checkpoint",
                choices=model_choices,
                value=default_key,
            )
            with gr.Accordion("Advanced Inference & Scoring Options", open=False):
                max_tokens_slider = gr.Slider(
                    label="Max New Tokens",
                    minimum=8,
                    maximum=64,
                    step=4,
                    value=engine.registry.backbone.max_new_tokens_default,
                )
                gt_input = gr.Textbox(
                    label="Optional Ground-Truth Answers (separate multiple answers with '|')",
                    placeholder="e.g., 45.00 | $45.00 (single GT scores max 33.3% VQA-Acc under 10-annotator formula)",
                    lines=1,
                )

            run_btn = gr.Button("Run VQA Inference", variant="primary")

        with gr.Column(scale=6):
            answer_html = gr.HTML(
                label="Predicted Answer",
                value='<div class="crossvqa-answer-box"><em>Run inference to view the predicted answer.</em></div>',
            )
            telemetry_md = gr.Markdown("Waiting for inference request.")
            model_card_md = gr.Markdown(
                format_model_card_md(
                    engine.registry.get_model(default_key),
                    engine.registry.is_cached(default_key),
                )
            )

    if examples:
        gr.Markdown("#### Curated Examples (`DEMO/assets/examples/`)")
        example_rows = [
            [
                ex["image_path"],
                ex["question"],
                " | ".join(ex["answers"]),
            ]
            for ex in examples
        ]
        gr.Examples(
            examples=example_rows,
            inputs=[image_input, question_input, gt_input],
            label="Click an example to populate inputs",
        )
    else:
        gr.Markdown(
            "> **Examples folder is empty (`DEMO/assets/examples/`).** Upload your own document or scene image above, "
            "or drop image files into `DEMO/assets/examples/` (or run `python DEMO/scripts/fetch_examples.py`)."
        )

    def _on_model_change(model_key: str) -> str:
        spec = engine.registry.get_model(model_key)
        return format_model_card_md(spec, engine.registry.is_cached(model_key))

    model_dropdown.change(fn=_on_model_change, inputs=[model_dropdown], outputs=[model_card_md])

    @gpu_wrap
    def _run_single(
        image,
        question: str,
        model_key: str,
        max_new_tokens: int,
        raw_gt: str,
        progress=gr.Progress(track_tqdm=True),
    ):
        if image is None:
            raise gr.Error("Please upload or select an input image first.")
        if not (question or "").strip():
            raise gr.Error("Please enter a question.")

        progress(0.05, desc="Preparing request...")
        gts = parse_ground_truths(raw_gt)
        try:
            res = engine.predict(
                image=image,
                question=question,
                model_key=model_key,
                max_new_tokens=int(max_new_tokens),
                ground_truths=gts,
                progress_callback=lambda frac, msg: progress(frac, desc=msg),
            )
        except HubAccessError as exc:
            status = engine.get_hub_status(refresh=False)
            banner_html = format_hub_status_html(status, engine.status_summary())
            err_box = (
                f'<div class="crossvqa-banner error"><strong>Checkpoint Download Failed:</strong><br>'
                f"<code>{html.escape(str(exc))}</code></div>"
            )
            return err_box, f"**Error:** `{exc}`", _on_model_change(model_key), banner_html

        escaped_ans = html.escape(res.answer or "(empty prediction)")
        ans_box = (
            f'<div class="crossvqa-answer-box">'
            f'<div style="font-size:0.85rem;color:#475569;margin-bottom:4px;">Prediction from <strong>{html.escape(res.model_key)}</strong></div>'
            f'<div style="font-size:1.35rem;font-weight:700;">{escaped_ans}</div>'
            f"</div>"
        )

        metrics_line = ""
        if res.live_metrics:
            metrics_line = (
                f"\n- **Live Sample Score:** ANLS **{res.live_metrics['anls']:.2f}%** | "
                f"VQA-Accuracy **{res.live_metrics['vqa_accuracy']:.2f}%**"
            )

        router_line = ""
        if res.router_weights:
            rw = res.router_weights
            router_line = (
                f"\n- **Dual-LoRA Visual Router (`{rw.get('mode', 'soft')}`):** "
                f"`w_doc = {rw.get('w_doc', 0.0):.4f}` | `w_scene = {rw.get('w_scene', 0.0):.4f}`"
            )
            if "soft_w_doc" in rw and rw.get("mode") == "hard":
                router_line += f" *(raw soft probs: [{rw['soft_w_doc']:.4f}, {rw['soft_w_scene']:.4f}])*"

        load_line = (
            f"\n- **One-Time Download / Model Load:** `{res.load_ms:.1f} ms` *(cached for subsequent runs)*"
            if res.load_ms >= 50.0
            else ""
        )

        telemetry = (
            f"#### Runtime Telemetry\n"
            f"- **Inference Latency:** `{res.latency_ms:.1f} ms` ({res.tokens_generated} tokens @ `{res.tokens_per_sec:.2f} tok/s`)"
            f"{load_line}\n"
            f"- **Device / Dtype:** `{res.device}` (`{res.dtype}`) | **Input Size:** `{res.image_size[0]}x{res.image_size[1]}` px"
            f"{router_line}{metrics_line}"
        )
        status = engine.get_hub_status(refresh=False)
        banner_html = format_hub_status_html(status, engine.status_summary())
        return ans_box, telemetry, _on_model_change(model_key), banner_html

    run_btn.click(
        fn=_run_single,
        inputs=[image_input, question_input, model_dropdown, max_tokens_slider, gt_input],
        outputs=[answer_html, telemetry_md, model_card_md, hub_banner],
    )
    return image_input
