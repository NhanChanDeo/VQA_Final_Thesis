"""
Tab 3: Few-Shot Scaling Explorer — compares B1 vs B4 across 1%, 5%, 10%, 25%, 100% TextVQA budgets.
"""

from __future__ import annotations

from typing import Any, Callable, List
import gradio as gr

from DEMO.core.engine import CrossVQAEngine
from .theme import format_hub_status_html, parse_ground_truths

BUDGET_CHOICES = ["1%", "5%", "10%", "25%", "100%"]
BUDGET_TO_KEYS = {
    "1%": ("B1_pct_01", "B4_pct_01"),
    "5%": ("B1_pct_05", "B4_pct_05"),
    "10%": ("B1_pct_10", "B4_pct_10"),
    "25%": ("B1_pct_25", "B4_pct_25"),
    "100%": ("B1", "B4"),
}


def build_few_shot_tab(
    engine: CrossVQAEngine,
    gpu_wrap: Callable[[Callable[..., Any]], Callable[..., Any]],
    hub_banner: gr.HTML,
) -> gr.Image:
    gr.Markdown(
        "Test **Hypothesis H4** interactively: compare Target-Only (`B1`) against DocVQA-pretrained Sequential "
        "Transfer (`B4`) across low-resource TextVQA training budgets (`1% = 328 queries` up to `100% = 32,762 queries`)."
    )

    with gr.Row():
        with gr.Column(scale=4, min_width=340):
            fs_image = gr.Image(label="Input Image (Scene or Document)", type="pil", format="png", height=290)
            fs_question = gr.Textbox(
                label="Question",
                placeholder="Ask a question to inspect how predictions evolve with target data budget...",
                lines=2,
            )
            fs_gt = gr.Textbox(
                label="Optional Ground-Truth Answers (separate with '|')",
                lines=1,
            )
            budgets = gr.CheckboxGroup(
                label="Target TextVQA Data Budgets",
                choices=BUDGET_CHOICES,
                value=["1%", "10%", "100%"],
            )
            fs_btn = gr.Button("Run Few-Shot Scaling Comparison", variant="primary")

        with gr.Column(scale=8, min_width=640):
            fs_table = gr.Dataframe(
                label="B1 vs B4 Across Data Budgets",
                headers=[
                    "Budget",
                    "B1 Pred",
                    "B4 Pred",
                    "B1 ms",
                    "B4 ms",
                    "B1 ANLS/Acc",
                    "B4 ANLS/Acc",
                    "Status",
                ],
                datatype=["str", "str", "str", "number", "number", "str", "str", "str"],
                interactive=False,
                wrap=True,
            )
            fs_note = gr.Markdown(
                "On `NEW_test`, `B4` leads `B1` in Harmonic Mean across every budget (`+47.37%` at `1%` down to `+9.26%` at `100%`) "
                "because DocVQA initialization preserves `53.8%–58.9%` document capability while adapting to scene text (though TextVQA "
                "target accuracy stays flat-to-negative at `1%–25%`, refuting H4)."
            )

    @gpu_wrap
    def _run_few_shot(
        image,
        question: str,
        chosen_budgets: List[str],
        raw_gt: str,
        progress=gr.Progress(track_tqdm=True),
    ):
        if image is None:
            raise gr.Error("Please upload an input image first.")
        if not (question or "").strip():
            raise gr.Error("Please enter a question.")
        if not chosen_budgets:
            raise gr.Error("Select at least one data budget.")

        progress(0.02, desc="Preparing few-shot comparison...")
        ordered_budgets = [b for b in BUDGET_CHOICES if b in chosen_budgets]
        model_keys: List[str] = []
        for b in ordered_budgets:
            model_keys.extend(BUDGET_TO_KEYS[b])

        gts = parse_ground_truths(raw_gt)
        results = engine.compare(
            image=image,
            question=question,
            model_keys=model_keys,
            ground_truths=gts,
            progress_callback=lambda frac, msg: progress(frac, desc=msg),
        )
        res_map = {r.model_key: r for r in results}

        rows = []
        for b in ordered_budgets:
            k1, k4 = BUDGET_TO_KEYS[b]
            r1, r4 = res_map[k1], res_map[k4]
            s1 = f"{r1.live_metrics['anls']:.1f} / {r1.live_metrics['vqa_accuracy']:.1f}" if r1.live_metrics else "—"
            s4 = f"{r4.live_metrics['anls']:.1f} / {r4.live_metrics['vqa_accuracy']:.1f}" if r4.live_metrics else "—"
            errs = [e for e in (r1.error, r4.error) if e]
            status_str = "OK" if not errs else "; ".join(errs)
            rows.append(
                [
                    b,
                    r1.answer if not r1.error else "",
                    r4.answer if not r4.error else "",
                    r1.latency_ms,
                    r4.latency_ms,
                    s1,
                    s4,
                    status_str,
                ]
            )

        hub_status = engine.get_hub_status(refresh=False)
        banner_html = format_hub_status_html(hub_status, engine.status_summary())
        return rows, banner_html

    fs_btn.click(
        fn=_run_few_shot,
        inputs=[fs_image, fs_question, budgets, fs_gt],
        outputs=[fs_table, hub_banner],
    )
    return fs_image
