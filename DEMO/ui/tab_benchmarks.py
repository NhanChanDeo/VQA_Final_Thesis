"""
Tab 4: Zero-Compute Thesis Benchmark Dashboard reading CROSSVQA_RESULTS_TO_DATE.json
and EVALUATION/ALT_THREE_SPLITS/figures/test/.
"""

from __future__ import annotations

import gradio as gr

from DEMO.core.engine import CrossVQAEngine
from DEMO.core.metrics_bridge import collect_test_figures, extract_benchmark_tables, load_benchmark_summary


def build_benchmarks_tab(engine: CrossVQAEngine) -> None:
    summary = load_benchmark_summary(engine.registry.results_json_path)
    figures = collect_test_figures(engine.registry.figures_dir)

    if summary is None:
        gr.Markdown(
            "### Benchmark Data Unavailable\n"
            f"`{engine.registry.results_json_path.name}` was not found in this deployment root. "
            "Run inside the repository root or include the static JSON/figures when bundling for Cloud."
        )
        return

    gap_md, main_rows, few_rows = extract_benchmark_tables(summary)
    gr.Markdown(
        f"**Backbone:** `{summary.get('backbone', 'smolvlm_500m')}` &nbsp;|&nbsp; "
        f"**Namespace:** `{summary.get('namespace', 'ebs64_v2')}` &nbsp;|&nbsp; "
        f"**Seed:** `{summary.get('seed', 42)}` &nbsp;|&nbsp; "
        f"**Held-Out `NEW_test`:** `3,671` DocVQA / `3,980` TextVQA"
    )
    gr.Markdown(gap_md)

    gr.Markdown("### Held-Out `NEW_test` Main Experiment Matrix (`Z0`, `B1–B6`, `B3_2ep`, `M1`, & `Oracle` Bounds — 95% Cluster CI)")
    gr.Dataframe(
        value=main_rows,
        headers=[
            "Run",
            "DocVQA ANLS [95% CI]",
            "TextVQA Acc [95% CI]",
            "Harmonic Mean [95% CI]",
            "Transfer Gain vs B1",
            "Forgetting Rate vs B2",
        ],
        interactive=False,
        wrap=True,
    )

    gr.Markdown("### Held-Out `NEW_test` Few-Shot Scaling Matrix (`B1` vs `B4`, `1%–100%`)")
    gr.Dataframe(
        value=few_rows,
        headers=[
            "Run",
            "Target Budget",
            "DocVQA ANLS [95% CI]",
            "TextVQA Acc [95% CI]",
            "Harmonic Mean [95% CI]",
            "Transfer Gain vs B1",
            "Forgetting Rate vs B2",
        ],
        interactive=False,
        wrap=True,
    )

    if figures:
        gr.Markdown("### Publication Figures (`EVALUATION/ALT_THREE_SPLITS/figures/test/`)")
        gr.Gallery(
            value=figures,
            columns=2,
            height="auto",
            object_fit="contain",
            label="Held-Out Test Figures",
        )
