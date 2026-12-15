"""
Tab 2: Cross-Domain Arena — side-by-side comparison across Z0 and B1-B5 on one shared backbone.
"""

from __future__ import annotations

from typing import Any, Callable, List
import gradio as gr

from DEMO.core.engine import CrossVQAEngine
from .theme import format_hub_status_html, parse_ground_truths

PRESETS = {
    "Core Transfer & Proposed (Z0, B1, B2, B4, B6, M1)": ["Z0", "B1", "B2", "B4", "B6", "M1"],
    "Full Thesis Matrix (Z0, B1–B6, B3_2ep, M1)": ["Z0", "B1", "B2", "B3", "B3_2ep", "B4", "B5", "B6", "M1"],
    "Dual-LoRA Routing Ablation (B6, B6_soft, M1, M1_hard)": ["B6", "B6_soft", "M1", "M1_hard"],
    "Joint Budget Audit (B1, B2, B3, B3_2ep, M1)": ["B1", "B2", "B3", "B3_2ep", "M1"],
}


def build_arena_tab(
    engine: CrossVQAEngine,
    gpu_wrap: Callable[[Callable[..., Any]], Callable[..., Any]],
    hub_banner: gr.HTML,
) -> gr.Image:
    main_specs = engine.registry.list_models(group="main")
    main_keys = [m.key for m in main_specs]

    gr.Markdown(
        "Compare multiple checkpoints side-by-side on the same image and question using single-backbone PEFT "
        "adapter hot-swapping. Use this view to demonstrate **Transfer Gain** (`B4` vs `B1` on scenes) and "
        "**Catastrophic Forgetting** (`B4` vs `B2` on documents)."
    )

    with gr.Row():
        with gr.Column(scale=4, min_width=340):
            arena_image = gr.Image(label="Input Image", type="pil", format="png", height=290)
            arena_question = gr.Textbox(
                label="Question",
                placeholder="Enter question to broadcast across all selected checkpoints...",
                lines=2,
            )
            arena_gt = gr.Textbox(
                label="Optional Ground-Truth Answers (separate with '|')",
                placeholder="Optional: enables per-model ANLS and VQA-Accuracy columns",
                lines=1,
            )
            preset_radio = gr.Radio(
                label="Comparison Preset",
                choices=list(PRESETS.keys()),
                value="Core Transfer & Proposed (Z0, B1, B2, B4, B6, M1)",
            )
            selected_models = gr.CheckboxGroup(
                label="Selected Checkpoints",
                choices=main_keys,
                value=PRESETS["Core Transfer & Proposed (Z0, B1, B2, B4, B6, M1)"],
            )
            max_tok = gr.Slider(label="Max New Tokens", minimum=8, maximum=64, step=4, value=32)
            arena_btn = gr.Button("Run Side-by-Side Comparison", variant="primary")

        with gr.Column(scale=8, min_width=640):
            arena_table = gr.Dataframe(
                label="Model Comparison Results",
                headers=["Model", "Role", "Prediction", "ms", "Tok", "ANLS %", "Acc %", "Status"],
                datatype=["str", "str", "str", "number", "number", "str", "str", "str"],
                interactive=False,
                wrap=True,
            )
            arena_summary_md = gr.Markdown("Run a comparison to inspect predictions and transfer/forgetting behavior.")

    def _apply_preset(preset_name: str) -> List[str]:
        return PRESETS.get(preset_name, ["Z0", "B1", "B2", "B4", "B6", "M1"])

    preset_radio.change(fn=_apply_preset, inputs=[preset_radio], outputs=[selected_models])

    @gpu_wrap
    def _run_arena(
        image,
        question: str,
        model_keys: List[str],
        max_new_tokens: int,
        raw_gt: str,
        progress=gr.Progress(track_tqdm=True),
    ):
        if image is None:
            raise gr.Error("Please upload an input image first.")
        if not (question or "").strip():
            raise gr.Error("Please enter a question.")
        if not model_keys:
            raise gr.Error("Select at least one checkpoint to compare.")

        progress(0.02, desc="Starting comparison...")
        gts = parse_ground_truths(raw_gt)
        results = engine.compare(
            image=image,
            question=question,
            model_keys=model_keys,
            max_new_tokens=int(max_new_tokens),
            ground_truths=gts,
            progress_callback=lambda frac, msg: progress(frac, desc=msg),
        )

        rows = []
        by_key = {}
        for r in results:
            by_key[r.model_key] = r
            role = r.display_name.split("—", 1)[-1].strip() if "—" in r.display_name else r.display_name
            if r.router_weights and not r.error:
                rw = r.router_weights
                role = f"{role} [w={rw['w_doc']:.2f}/{rw['w_scene']:.2f}]"
            anls_str = f"{r.live_metrics['anls']:.2f}" if r.live_metrics else "—"
            acc_str = f"{r.live_metrics['vqa_accuracy']:.2f}" if r.live_metrics else "—"
            status_str = "OK" if not r.error else f"Error: {r.error}"
            rows.append(
                [
                    r.model_key,
                    role,
                    r.answer if not r.error else "",
                    r.latency_ms,
                    r.tokens_generated,
                    anls_str,
                    acc_str,
                    status_str,
                ]
            )

        notes = [f"Completed `{len(results)}` runs on `{engine.settings.device}` (`{engine.longest_edge}px` longest edge)."]
        if "B4" in by_key and "B1" in by_key and not by_key["B4"].error and not by_key["B1"].error:
            same = by_key["B4"].answer.lower() == by_key["B1"].answer.lower()
            notes.append(
                f"- **Transfer Check (`B4` vs `B1`):** `B4` -> `{by_key['B4'].answer}` | `B1` -> `{by_key['B1'].answer}` "
                + ("(identical)" if same else "(divergent predictions)")
            )
        if "B4" in by_key and "B2" in by_key and not by_key["B4"].error and not by_key["B2"].error:
            same_doc = by_key["B4"].answer.lower() == by_key["B2"].answer.lower()
            notes.append(
                f"- **Retention / Forgetting Check (`B4` vs `B2`):** `B4` -> `{by_key['B4'].answer}` | `B2` -> `{by_key['B2'].answer}` "
                + ("(preserved)" if same_doc else "(divergent predictions)")
            )

        hub_status = engine.get_hub_status(refresh=False)
        banner_html = format_hub_status_html(hub_status, engine.status_summary())
        return rows, "\n".join(notes), banner_html

    arena_btn.click(
        fn=_run_arena,
        inputs=[arena_image, arena_question, selected_models, max_tok, arena_gt],
        outputs=[arena_table, arena_summary_md, hub_banner],
    )
    return arena_image
