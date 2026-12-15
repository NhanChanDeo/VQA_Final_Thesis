# CrossVQA — Phase D Offline Evaluation Suite (`EVALUATION/`)

Offline, CPU-only statistical evaluation (`EvalAIAnswerProcessor` + 10-way Leave-One-Out TextVQA Accuracy, Cluster Block Bootstrap $B=2,000$ & Cluster Sign-Flip Permutation $P=5,000$ by `ucsf_document_id`/`image_id`), subgroup slice analysis, thesis visualization, and `200/200` `E1–E7` error taxonomy tooling across **11 locked main runs (`Z0`, `B1–B6`, `B6_soft`, `B3_2ep`, `M1`, `M1_hard`)** and **8 few-shot runs (`B1`/`B4` at `1%–25%`)**.

> **Scope Note:** `M2`, `M3`, `Given-OCR`, and `VALIDATION_AS_TEST/` remain outside current evaluation runs (`Future Work`). All primary benchmarks come from the leak-free `ALT_THREE_SPLITS` partition (`gamusa/docvqa-canonical@three-splits` & `gamusa/textvqa-canonical@three-splits`).

---

## 1. Directory Layout

```text
EVALUATION/
├── README.md
└── ALT_THREE_SPLITS/
    ├── 00_Run_Evaluation_Suite_Colab.ipynb # End-to-end Colab runner (test inference + stats + figures + sync)
    ├── evaluate_statistical_suite.py       # 95% Sample + Cluster Bootstrap CIs, all-pairs permutation matrix
    ├── slice_error_analysis.py             # Question prefix, answer type, OCR density, consensus slices
    ├── generate_thesis_figures.py          # 300-dpi thesis PNGs (bars+CI, Pareto, TG-vs-FR, training dynamics)
    ├── sample_error_taxonomy.py            # Stratified E1–E7 sampler + deterministic rule-based pre-tagger
    ├── summarize_error_taxonomy.py         # Aggregates annotated E1–E7 CSV into MD/TeX tables & figure
    ├── 01_Error_Taxonomy_Inspector.ipynb   # Interactive E1–E7 viewer/labeler (Colab + Local CPU compatible)
    ├── 02_Few_Shot_Comparison.ipynb        # Interactive 1%->100% B1 vs B4 scaling explorer (Colab + Local CPU)
    ├── results/
    │   ├── validation/                     # Development diagnostics (Z0, B1–B6, B6_soft, B3_2ep, M1, M1_hard)
    │   └── test/                           # Held-out NEW_test verdict tables + 200/200 E1-E7 error CSV/kit
    │       └── error_review_kit/           # Blind HTML sheets (partner_1/2, all_200_review) & E1-E7 collage
    └── figures/
        ├── validation/                     # Figures rendered on NEW_validation (7 PNGs)
        └── test/                           # Final thesis figures rendered on NEW_test (7 PNGs)
```

**Split Isolation Rule:** Outputs from `--eval_split validation` and `--eval_split test` are strictly separated into `results/{eval_split}/` and `figures/{eval_split}/` so `validation` diagnostics never overwrite held-out `test` verdicts.

---

## 2. Reproducible Commands

### A. Evaluate Completed `validation` Runs (`Z0`, `B1–B6`, `B3_2ep`, `M1`)
```bash
python EVALUATION/ALT_THREE_SPLITS/evaluate_statistical_suite.py --eval_split validation --namespace ebs64_v2
python EVALUATION/ALT_THREE_SPLITS/slice_error_analysis.py --eval_split validation --namespace ebs64_v2
python EVALUATION/ALT_THREE_SPLITS/generate_thesis_figures.py --eval_split validation --namespace ebs64_v2
python EVALUATION/ALT_THREE_SPLITS/sample_error_taxonomy.py --eval_split validation --namespace ebs64_v2 --exps B4 B1 B2 B5 B3_2ep M1
python EVALUATION/ALT_THREE_SPLITS/summarize_error_taxonomy.py --csv EVALUATION/ALT_THREE_SPLITS/results/validation/error_taxonomy_200_B4.csv --use_suggested_preview
```

### B. Evaluate Held-Out `test` Split (includes automatic `--rescore_preds` Official EvalAI + LOO sync)
```bash
python EVALUATION/ALT_THREE_SPLITS/evaluate_statistical_suite.py --eval_split test --namespace ebs64_v2
python EVALUATION/ALT_THREE_SPLITS/slice_error_analysis.py --eval_split test --namespace ebs64_v2
python EVALUATION/ALT_THREE_SPLITS/generate_thesis_figures.py --eval_split test --namespace ebs64_v2
python EVALUATION/ALT_THREE_SPLITS/sample_error_taxonomy.py --eval_split test --namespace ebs64_v2 --exps B4 B1 B2 B5 B3_2ep M1
```
*(By default `_eval_common.py` also includes `B3_2ep=ebs64_v2_b3_2ep/B3_joint/seed_42` alongside the 10 `ebs64_v2` main runs so all 11 models are analyzed consistently across tables, slices, and figures.)*

### C. Experiment Aliases, Fallbacks & Manual Sampling Controls
- **Alias / Fallback resolution (`evaluate_statistical_suite.py`, `slice_error_analysis.py`):**
  - `--exp_alias M2=M2_dual_lora_align_infonce` or `--exp_alias B4=ebs64_v2/B4_seq_doc2text/seed_42` maps a logical experiment label to an alternate run folder or relative run path and records `resolved_exp`, `source_namespace`, and `used_fallback` in `statistical_summary.json`.
  - `--fallback_namespaces ebs64_v2 default` falls back across namespaces if an experiment is absent in `--namespace`.
  - `--strict_exps` raises an error on missing runs instead of skipping them.
- **Per-split sample counts (`sample_error_taxonomy.py`):**
  - `--n_docvqa 100 --n_textvqa 100` (or `all` / `0` / `-1` for uncapped failure export from that domain).

---

## 3. Thesis Section Traceability (`Chapter III`)

| Thesis Section | Source Script | Generated Artifact (`{split}` = `validation` or `test`) |
| :--- | :--- | :--- |
| **III.3.2.2 / III.3.2.3.1** | `evaluate_statistical_suite.py` | `results/{split}/statistical_summary.json`, `main_results_table.md/.tex`, `pairwise_significance_{docvqa,textvqa}.csv` |
| **III.3.2.3.2** (Few-Shot) | `evaluate_statistical_suite.py` + `generate_thesis_figures.py` | `results/{split}/few_shot_table.md/.tex`, `figures/{split}/fig_few_shot_learning_curve.png` |
| **III.3.2.3.3** (Dynamics & Pareto) | `generate_thesis_figures.py` | `figures/{split}/fig_baseline_grouped_bars.png`, `fig_pareto_tradeoff.png`, `fig_transfer_vs_forgetting.png`, `fig_training_dynamics.png` |
| **III.3.2.4 / Diagnostics** | `slice_error_analysis.py` | `results/{split}/slice_diagnostics.json/.md`, `figures/{split}/fig_subgroup_breakdown.png` |
| **III.3.3.1** (`E1–E7` Errors) | `sample_error_taxonomy.py` + `summarize_error_taxonomy.py` + `01_Error_Taxonomy_Inspector.ipynb` | `results/{split}/error_taxonomy_*_{exp}.csv`, `error_taxonomy_summary_{exp}.md/.tex`, `figures/{split}/fig_error_taxonomy_{exp}.png` |
