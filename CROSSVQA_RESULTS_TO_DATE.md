# CrossVQA — Consolidated TRAIN, EVALUATION & Hugging Face Hub Results to Date

- **Updated:** `2026-12-15` (Final `Z0, B1–B6, B3_2ep, M1` Locked-In Sync) | **Backbone:** `HuggingFaceTB/SmolVLM-500M-Base` (`smolvlm_500m`) | **Namespaces:** `ebs64_v2`, `ebs64_v2_b3_2ep` | **Seed:** `42`
- **Metric & Statistical Protocol:** Official `EvalAIAnswerProcessor` + 10-way Leave-One-Out (LOO) TextVQA Accuracy (`TRAIN/src/metrics.py`); **Cluster-Level Block Bootstrap 95% CIs** (`B = 2,000`) and **Cluster-Level Paired Sign-Flip Permutation Tests** (`P = 5,000`, grouped by `ucsf_document_id` $G = 602$ for `NEW_test` DocVQA and `image_id` $G = 2,537$ for `NEW_test` TextVQA).
- **Hugging Face Checkpoint Repo:** `gamusa/crossvqa-checkpoints` (`alt_three_splits/{ebs64_v2,ebs64_v2_b3_2ep}/smolvlm_500m`, `172` files, `1,868.01 MB`, last modified `2026-12-13 19:33:21+00:00`)
- **Parity Verification:** All `13/13` prior `Z0`/`B1–B5`/Few-Shot checkpoints verified (`max |diff| = 0.000000`); `B6_ind_dual_hard` and `M1_dual_lora` uploaded & synced to both `gamusa/crossvqa-checkpoints` and `origin/main` (`822c76c`).
- **Machine-Readable Companion:** `CROSSVQA_RESULTS_TO_DATE.json`

---

## 1. Executive Progress Matrix

| Experiment / Track | Local `TRAIN/` | HF Hub `best/` Checkpoints | `NEW_validation` Eval (`3,141` / `2,860`) | Held-Out `NEW_test` Eval (`3,671` / `3,980`) |
| :--- | :---: | :---: | :---: | :---: |
| **Z0** (Frozen Zero-Shot + Domain Gap) | Complete (Refreshed `NEW_val`) | N/A (Frozen Base) | Complete | Complete |
| **B1** (Target-Only TextVQA) | Complete | Complete (`best` + `latest`) | Complete | Complete |
| **B2** (Source-Only DocVQA) | Complete | Complete (`best` + `latest`) | Complete | Complete |
| **B3** (Joint Interleaved, 1 ep / `1,105` steps) | Complete | Complete (`best` + `latest`) | Complete | Complete |
| **B3\_2ep** (Joint Interleaved, 2 ep / `2,212` steps) | **Complete (`ebs64_v2_b3_2ep`)** | **Complete (`best` + `latest`)** | **Complete (`64.03%` HM)** | **Complete (`64.85%` HM Upper Bound)** |
| **B4** (Seq Doc → Text) | Complete | Complete (`best` + `latest`) | Complete | Complete |
| **B5** (Reverse Text → Doc) | Complete | Complete (`best` + `latest`) | Complete | Complete |
| **B6 / B6\_soft** (Ind. Dual-LoRA `B2+B1` + Router) | **Complete (`04_`, 200 mb / 50 opt)** | **Complete (`best` + `latest`)** | **Complete (`B6` & `B6_soft`)** | **Complete (`B6` & `B6_soft`)** |
| **M1 / M1\_hard** (Dual-LoRA + Soft Router + `1:4` Anchor) | **Complete (`04_`, 2 ep / 1,280 opt)** | **Complete (`best` + `latest`)** | **Complete (`M1` & `M1_hard`)** | **Complete (`M1` & `M1_hard`)** |
| **Few-Shot `B1` (`1%, 5%, 10%, 25%`)** | Complete (`4/4`) | Complete (`4/4`) | `val_metrics.json` Ready | Complete (`4/4`) |
| **Few-Shot `B4` (`1%, 5%, 10%, 25%`)** | Complete (`4/4`) | Complete (`4/4`) | `val_metrics.json` Ready | Complete (`4/4`) |
| **Error Taxonomy (`B4`, 200 samples)** | N/A | N/A | N/A | **Complete (`200/200` + Partner Kit)** |
| **M2 / M3 / Given-OCR / InfoNCE** | Implemented Prototypes (`TRAIN/src`) | **Future Work (Unverified on GPU)** | Excluded | Excluded |

## 2. Phase A8/A9 Zero-Shot Representation Domain Gap (`Z0`)

Source: `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/Z0/domain_gap_metrics.json` (`n_doc = 794`, `n_scene = 794`, `dedup_by_image_id = True` on `NEW_validation`)

- **RKHS MMD:** `0.916774`
- **5-Fold Linear Probe Accuracy:** `99.56%` (error rate `0.004408`)
- **Proxy A-Distance ($d_A$):** `1.982366` (near theoretical ceiling `2.0`, confirming strong domain separation — Hypothesis **H1**).
- **Methodological Note:** `Z0` strictly establishes empirical headroom (`0.68%` DocVQA ANLS / `23.70%` TextVQA Official Acc on `NEW_validation`; `0.84%` / `24.08%` on `NEW_test`) and zero-shot task-format alignment for `HuggingFaceTB/SmolVLM-500M-Base`; pretraining corpus purity vs. contamination cannot be inferred from zero-shot scores alone. `TRAIN/ALT_THREE_SPLITS/notebooks/00_Z0_ZeroShot_and_DomainGap.ipynb` is locked strictly to `smolvlm_500m` on `NEW_validation`.

## 3. `TRAIN` Phase & Training Budget Fairness (`ebs64_v2`)

| Run | Profile | Epochs (Per-Domain) | Steps Logged | Cumulative Opt. Steps | Elapsed | Final / Min Loss | Peak VRAM | HF `best/` Uploaded (UTC) | Artifact Path |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Z0** | `l4_24gb` | 0 | 0 | 0 (0.0x) | — | — | — | — | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/Z0` |
| **B1** | `t4_16gb` | 2 TextVQA | 1,024 | 1,024 (1.0x Text) | 18.39 h | 0.4851 / 0.3656 | 7.08 GB | 2026-11-27 21:59:23 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/B1_target_only/seed_42` |
| **B2** | `t4_16gb` | 2 DocVQA | 1,186 | 1,186 (1.0x Doc) | 4.08 h | 0.5802 / 0.3175 | 7.08 GB | 2026-11-28 04:17:23 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/B2_source_only/seed_42` |
| **B3** | `t4_16gb` | 1 Doc + 1 Text | 1,105 | 1,105 (0.5x per-domain) | 21.85 h | 0.6897 / 0.4444 | 7.13 GB | 2026-11-29 04:34:38 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/B3_joint/seed_42` |
| **B3\_2ep** | `l4_24gb` | 2 Doc + 2 Text | 2,212 | 2,212 (1.0x per-domain) | resumed (`2830.55 s` final) | 0.4949 / 0.2737 | 13.50 GB | `ebs64_v2_b3_2ep` (`2026-12-13 19:33:21`) | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2_b3_2ep/B3_joint/seed_42` |
| **B4** | `l4_24gb` | 2 Doc + 2 Text | 1,024 (+B2) | 2,210 (2.0x total) | 10.54 h | 0.4855 / 0.3134 | 13.23 GB | 2026-11-28 17:06:15 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/B4_seq_doc2text/seed_42` |
| **B5** | `l4_24gb` | 2 Text + 2 Doc | 1,186 (+B1) | 2,210 (2.0x total) | 13.42 h | 0.3261 / 0.2517 | 13.26 GB | 2026-11-29 07:40:15 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/B5_seq_text2doc/seed_42` |
| **B6** | `l4_24gb` | Router-Only (`B2+B1`) | 50 opt (200 mb) | 50 (+2,210 frozen) | **0.60 h** | 0.0463 / 0.0008 | 15.64 GB | **2026-12-11 23:58:04** | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/B6_ind_dual_hard/seed_42` |
| **M1** | `l4_24gb` | 2 Doc (`B2`) + 2 Text (`1:4` Anchor) | 1,280 opt (5,120 mb) | 2,466 cumulative | **9.87 h** | 0.5698 / 0.3830 | 13.40 GB | **2026-12-12 09:50:25** | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/M1_dual_lora/seed_42` |
| **B1_pct_01** | `t4_16gb` | 2 (1% Text) | 10 (opt 12) | 12 | resumed | 0.8346 / 0.8346 | 6.89 GB | 2026-12-01 22:34:52 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B1_pct_01/seed_42` |
| **B1_pct_05** | `t4_16gb` | 2 (5% Text) | 50 (opt 52) | 52 | resumed | 0.8453 / 0.6748 | 6.91 GB | 2026-12-02 02:26:21 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B1_pct_05/seed_42` |
| **B1_pct_10** | `t4_16gb` | 2 (10% Text) | 102 (opt 104) | 104 | resumed | 0.8228 / 0.5367 | 6.96 GB | 2026-12-02 07:42:46 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B1_pct_10/seed_42` |
| **B1_pct_25** | `t4_16gb` | 2 (25% Text) | 256 (opt 256) | 256 | resumed | 0.7469 / 0.4416 | 7.11 GB | 2026-12-02 16:05:34 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B1_pct_25/seed_42` |
| **B4_pct_01** | `t4_16gb` | 2 (1% + B2) | 10 (opt 12) | 1,198 | resumed | 0.6278 / 0.6278 | 6.89 GB | 2026-12-02 00:01:02 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B4_pct_01/seed_42` |
| **B4_pct_05** | `t4_16gb` | 2 (5% + B2) | 50 (opt 52) | 1,238 | resumed | 0.6596 / 0.5792 | 6.91 GB | 2026-12-02 04:29:53 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B4_pct_05/seed_42` |
| **B4_pct_10** | `t4_16gb` | 2 (10% + B2) | 102 (opt 104) | 1,290 | resumed | 0.8792 / 0.5262 | 6.96 GB | 2026-12-02 10:37:20 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B4_pct_10/seed_42` |
| **B4_pct_25** | `t4_16gb` | 2 (25% + B2) | 256 (opt 256) | 1,442 | 5.42 h | 0.7597 / 0.4012 | 7.11 GB | 2026-12-02 23:14:57 | `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/B4_pct_25/seed_42` |

> **Budget Fairness Resolution (`B3` vs. `B3_2ep`):** `B3` ran `epochs = 1` (`1,105` optimizer steps = 1 pass DocVQA + 1 pass TextVQA), matching single-stage `B1` (`1,024`) and `B2` (`1,186`) in total gradient updates, but receiving **50% fewer per-domain exposures** and **half the cumulative steps** of sequential two-stage `B4` / `B5` (`2,210` steps). Completing **`B3_2ep`** (`2,212` steps, `2` full epochs = exposure-matched to `B4`/`B5`, `ebs64_v2_b3_2ep`) resolves this confound cleanly: Joint Training leaps from `57.58%` to **`64.85%` HM** (`+8.48%` DocVQA `p=0.0002`, `+6.34%` TextVQA `p=0.0002`), establishing the **Full-Data Joint Upper Bound** when simultaneous multi-domain retraining from scratch (`~2,212` steps) is permitted, whereas **`M1` (`61.05%` HM)** remains the **#1 Continual / Modular Architecture** when reusing frozen Stage-1 adapters (`B2`) without full source retraining.

## 4. `EVALUATION` Phase: `NEW_validation` vs. Held-Out `NEW_test` (`Z0`, `B1–B6`, `B3_2ep`, `M1`)

### 4.1. Held-Out `NEW_test` (`3,671` DocVQA `G=602` / `3,980` TextVQA `G=2,537` — Final Thesis Benchmark)

Sources: `EVALUATION/ALT_THREE_SPLITS/results/test/main_results_table.md` & `statistical_summary.json`

| Run | DocVQA ANLS (95% Cluster CI) | Doc Acc | Text ANLS | TextVQA Official Acc (95% Cluster CI) | Harmonic Mean | TG vs `B1` (Cluster $p$) | FR vs `B2` (Cluster $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Z0** | 0.84 [0.55, 1.18] (cl. ±0.32) | 0.13 | 30.77 | 24.08 [22.65, 25.40] (cl. ±1.37) | **1.62** | -30.60 (`p=0.0002`) | +66.85 (`p=0.0002`) |
| **B1** | 43.09 [41.05, 45.23] (cl. ±2.09) | 13.54 | 70.56 | 54.68 [53.17, 56.22] (cl. ±1.52) | **48.20** | — | +24.60 (`p=0.0002`) |
| **B2** | 67.69 [65.63, 69.84] (cl. ±2.11) | 23.65 | 55.62 | 39.77 [38.23, 41.23] (cl. ±1.50) | **50.10** | -14.91 (`p=0.0002`) | — |
| **B3** | 63.25 [61.25, 65.32] (cl. ±2.04) | 21.76 | 68.69 | 52.84 [51.36, 54.35] (cl. ±1.49) | **57.58** | -1.84 (`p=0.0030`) | +4.44 (`p=0.0002`) |
| **B3\_2ep** | **71.73** [69.82, 73.78] (cl. ±1.98) | **26.43** | **74.32** | **59.18** [57.68, 60.63] (cl. ±1.48) | **64.85** | **+4.50** (`p=0.0002`) | **-4.04** (`p=0.0002`) |
| **B4** | 56.04 [54.07, 57.99] (cl. ±1.96) | 18.87 | 74.17 | **58.96** [57.51, 60.45] (cl. ±1.47) | **57.46** | **+4.28** (`p=0.0002`) | +11.65 (`p=0.0002`) |
| **B5** | **71.36** [69.27, 73.48] (cl. ±2.11) | 25.78 | 64.33 | 48.14 [46.54, 49.69] (cl. ±1.57) | **57.49** | -6.55 (`p=0.0002`) | **-3.67** (`p=0.0002`) |
| **B6** | 63.55 [61.41, 65.70] (cl. ±2.14) | 21.64 | 68.31 | 52.90 [51.33, 54.38] (cl. ±1.52) | **57.74** | -1.78 (`p=0.0070`) | +4.14 (`p=0.0002`) |
| **B6\_soft** | 63.69 [61.60, 65.85] (cl. ±2.12) | 21.67 | 68.37 | 52.86 [51.33, 54.37] (cl. ±1.52) | **57.77** | -1.82 (`p=0.0048`) | +4.00 (`p=0.0002`) |
| **M1** | **66.50** [64.45, 68.48] (cl. ±2.02) | **23.71** | **72.12** | **56.43** [54.90, 57.94] (cl. ±1.52) | **61.05** | **+1.75** (`p=0.0096`) | **+1.19** (`p=0.0634` n.s.) |
| **M1\_hard** | 63.47 [61.30, 65.64] (cl. ±2.17) | 21.61 | 71.84 | 56.30 [54.78, 57.81] (cl. ±1.51) | **59.67** | +1.62 (`p=0.0146`) | +4.22 (`p=0.0002`) |

**Key Pairwise Cluster-Level Permutation Tests (`test`, `5,000` cluster sign-flips):**

Sources: `EVALUATION/ALT_THREE_SPLITS/results/test/pairwise_significance_docvqa.csv` & `pairwise_significance_textvqa.csv`

| Comparison (`a` → `b`) | DocVQA $\Delta$ (`cluster_p`, W/T/L) | TextVQA $\Delta$ (`cluster_p`, W/T/L) |
| :--- | :---: | :---: |
| **`Z0` → `B2`** | `+66.85%` (`p=0.0002`, 2627/1035/9) | `+15.69%` (`p=0.0002`, 1000/2667/313) |
| **`B1` → `B4`** | `+12.95%` (`p=0.0002`, 986/2322/363) | `+4.28%` (`p=0.0002`, 496/3184/300) |
| **`B3` → `B4`** | `-7.21%` (`p=0.0002`, 503/2294/874) | `+6.13%` (`p=0.0002`, 556/3136/288) |
| **`B1` → `B3`** | `+20.16%` (`p=0.0002`, 1286/2072/313) | `-1.84%` (`p=0.0016`, 314/3270/396) |
| **`B3` → `B3_2ep`** | **`+8.48%`** (`p=0.0002`, 793/2556/322) | **`+6.34%`** (`p=0.0002`, 544/3158/278) |
| **`B4` → `B3_2ep`** | **`+15.70%`** (`p=0.0002`, 1126/2246/299) | `+0.21%` (`p=0.6673` n.s., 275/3420/285) |
| **`B5` → `B3_2ep`** | `+0.37%` (`p=0.5133` n.s., 452/2797/422) | **`+11.04%`** (`p=0.0002`, 805/2884/291) |
| **`M1` → `B3_2ep`** | `+5.23%` (`p=0.0002`, 634/2680/357) | `+2.75%` (`p=0.0002`, 398/3298/284) |
| **`B6` → `B3_2ep`** | `+8.18%` (`p=0.0002`, 839/2467/365) | `+6.27%` (`p=0.0002`, 560/3124/296) |
| **`B2` → `B5`** | `+3.67%` (`p=0.0002`, 653/2613/405) | `+8.37%` (`p=0.0002`, 715/2905/360) |
| **`B4` → `B5`** | `+15.32%` (`p=0.0002`, 1139/2214/318) | `-10.83%` (`p=0.0002`, 316/2831/833) |
| **`B2` → `M1`** | `-1.19%` (`p=0.0682` n.s., 505/2637/529) | `+16.66%` (`p=0.0002`, 1011/2708/261) |
| **`B1` → `M1`** | `+23.41%` (`p=0.0002`, 1394/2017/260) | **`+1.75%`** (`p=0.0086`, 485/3091/404) |
| **`B4` → `M1`** | **`+10.46%`** (`p=0.0002`, 962/2305/404) | `-2.54%` (`p=0.0004`, 291/3280/409) |
| **`B6` → `M1`** | **`+2.95%`** (`p=0.0002`, 459/2961/251) | **`+3.53%`** (`p=0.0002`, 425/3281/274) |
| **`M1_hard` → `M1`** | **`+3.04%`** (`p=0.0002`, 463/2956/252) | `+0.13%` (`p=0.5271` n.s., 36/3901/43) |

### 4.2. `NEW_validation` (`3,141` DocVQA `G=421` / `2,860` TextVQA `G=1,775` — Development Diagnostics)

Sources: `EVALUATION/ALT_THREE_SPLITS/results/validation/main_results_table.md` & `statistical_summary.json`

| Run | DocVQA ANLS (95% Cluster CI) | Doc Acc | Text ANLS | TextVQA Official Acc (95% Cluster CI) | Harmonic Mean | TG vs `B1` (Cluster $p$) | FR vs `B2` (Cluster $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Z0** | 0.68 [0.40, 0.99] (cl. ±0.30) | 0.16 | 30.55 | 23.70 [22.18, 25.31] (cl. ±1.56) | **1.32** | -30.14 (`p=0.0002`) | +65.17 (`p=0.0002`) |
| **B1** | 44.19 [41.72, 46.43] (cl. ±2.36) | 13.31 | 70.24 | 53.84 [51.92, 55.73] (cl. ±1.90) | **48.54** | — | +21.66 (`p=0.0002`) |
| **B2** | 65.85 [63.15, 68.53] (cl. ±2.69) | 22.63 | 54.59 | 38.44 [36.75, 40.17] (cl. ±1.71) | **48.54** | -15.40 (`p=0.0002`) | — |
| **B3** | 61.87 [59.09, 64.60] (cl. ±2.76) | 20.60 | 68.94 | 53.09 [51.21, 54.98] (cl. ±1.89) | **57.15** | -0.75 (`p=0.2689`) | +3.98 (`p=0.0002`) |
| **B3\_2ep** | **71.34** [68.70, 73.84] (cl. ±2.57) | **25.78** | **73.85** | **58.08** [56.18, 59.84] (cl. ±1.83) | **64.03** | **+4.23** (`p=0.0002`) | **-5.49** (`p=0.0002`) |
| **B4** | 57.26 [54.70, 59.90] (cl. ±2.60) | 18.69 | 73.87 | 58.54 [56.74, 60.31] (cl. ±1.79) | **57.89** | **+4.70** (`p=0.0002`) | +8.59 (`p=0.0002`) |
| **B5** | 71.10 [68.32, 73.68] (cl. ±2.68) | 25.39 | 64.65 | 47.86 [45.93, 49.67] (cl. ±1.87) | **57.21** | -5.98 (`p=0.0002`) | -5.25 (`p=0.0002`) |
| **B6** | 64.00 [61.23, 66.78] (cl. ±2.78) | 21.95 | 68.38 | 52.56 [50.64, 54.35] (cl. ±1.85) | **57.72** | -1.28 (`p=0.0948`) | +1.85 (`p=0.0100`) |
| **B6\_soft** | 64.33 [61.56, 67.01] (cl. ±2.72) | 22.06 | 68.32 | 52.79 [50.91, 54.55] (cl. ±1.82) | **57.99** | -1.06 (`p=0.1686`) | +1.52 (`p=0.0330`) |
| **M1** | **66.43** [63.83, 69.08] (cl. ±2.62) | **23.40** | **71.35** | 55.50 [53.58, 57.35] (cl. ±1.88) | **60.48** | **+1.66** (`p=0.0280`) | **-0.59** (`p=0.4133` n.s.) |
| **M1\_hard** | 64.18 [61.40, 66.92] (cl. ±2.76) | 22.04 | 71.54 | 55.79 [53.93, 57.63] (cl. ±1.85) | **59.70** | +1.95 (`p=0.0100`) | +1.66 (`p=0.0226`) |

**Key Pairwise Cluster-Level Permutation Tests (`validation`, `5,000` cluster sign-flips):**

| Comparison (`a` → `b`) | DocVQA $\Delta$ (`cluster_p`, W/T/L) | TextVQA $\Delta$ (`cluster_p`, W/T/L) |
| :--- | :---: | :---: |
| **`Z0` → `B2`** | `+65.17%` (`p=0.0002`, 2190/938/13) | `+14.74%` (`p=0.0002`, 703/1918/239) |
| **`B1` → `B4`** | `+13.08%` (`p=0.0002`, 842/1995/304) | `+4.70%` (`p=0.0002`, 328/2338/194) |
| **`B3` → `B4`** | `-4.60%` (`p=0.0002`, 498/1954/689) | `+5.44%` (`p=0.0002`, 368/2296/196) |
| **`B1` → `B3`** | `+17.68%` (`p=0.0002`, 1025/1802/314) | `-0.75%` (`p=0.2775`, 235/2358/267) |
| **`B3` → `B3_2ep`** | **`+9.47%`** (`p=0.0002`, 735/2165/241) | **`+4.98%`** (`p=0.0002`, 359/2295/206) |
| **`B4` → `B3_2ep`** | **`+14.07%`** (`p=0.0002`, 925/1945/271) | `-0.46%` (`p=0.4591` n.s., 219/2401/240) |
| **`B5` → `B3_2ep`** | `+0.24%` (`p=0.6967` n.s., 350/2474/317) | **`+10.22%`** (`p=0.0002`, 591/2023/246) |
| **`M1` → `B3_2ep`** | `+4.90%` (`p=0.0002`, 514/2325/302) | `+2.58%` (`p=0.0002`, 276/2388/196) |
| **`B6` → `B3_2ep`** | `+7.34%` (`p=0.0002`, 656/2190/295) | `+5.51%` (`p=0.0002`, 383/2270/207) |
| **`B2` → `B5`** | `+5.25%` (`p=0.0002`, 570/2269/302) | `+9.42%` (`p=0.0002`, 544/2066/250) |
| **`B4` → `B5`** | `+13.84%` (`p=0.0002`, 920/1922/299) | `-10.68%` (`p=0.0002`, 279/1949/632) |
| **`B2` → `M1`** | `+0.59%` (`p=0.3969` n.s., 465/2270/406) | `+17.06%` (`p=0.0002`, 740/1922/198) |
| **`B1` → `M1`** | `+22.25%` (`p=0.0002`, 1179/1713/249) | `+1.66%` (`p=0.0302`, 317/2265/278) |
| **`B6` → `M1`** | `+2.44%` (`p=0.0002`, 370/2549/222) | `+2.94%` (`p=0.0004`, 306/2347/207) |
| **`M1_hard` → `M1`** | `+2.25%` (`p=0.0002`, 361/2558/222) | `-0.29%` (`p=0.1436` n.s., 19/2814/27) |

## 5. Few-Shot Target Scaling Matrix (`H4`, Across `1%–100%`)

### 5.1. Held-Out `NEW_test` (`3,671` DocVQA / `3,980` TextVQA — Final Benchmark)

Sources: `EVALUATION/ALT_THREE_SPLITS/results/test/few_shot_table.md`, `statistical_summary.json`

| TextVQA Fraction (Queries / Images) | `B1` Doc ANLS | `B1` Text Acc | `B1` HM | `B4` Doc ANLS | `B4` Text Acc | `B4` HM | $\Delta$ Text (`B4 - B1`, Cluster $p$) | $\Delta$ HM (`B4 - B1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1%`** (328 / 208) | 1.42% | 44.59% | 2.76% | 58.30% | 43.97% | 50.13% | `-0.63%` (`p=0.3583`) | **`+47.37%`** |
| **`5%`** (1,637 / 1,040) | 13.70% | 48.36% | 21.35% | 57.18% | 47.82% | 52.08% | `-0.54%` (`p=0.4001`) | **`+30.73%`** |
| **`10%`** (3,277 / 2,081) | 26.78% | 50.08% | 34.90% | 58.91% | 49.65% | 53.89% | `-0.43%` (`p=0.5017`) | **`+18.99%`** |
| **`25%`** (8,191 / 5,202) | 41.61% | 52.83% | 46.55% | 53.77% | 50.54% | 52.10% | **`-2.30%`** (`p=0.0006`) | **`+5.55%`** |
| **`100%`** (32,762 / 20,807) | 43.09% | 54.68% | 48.20% | 56.04% | 58.96% | 57.46% | **`+4.28%`** (`p=0.0002`) | **`+9.26%`** |

**Conclusion on Hypothesis H4 (REFUTED on Few-Shot Target Transfer):**
- Under pre-registered falsification criteria (`TG <= 0` across `1%–25%`), **Hypothesis H4 is explicitly REFUTED**: Stage-1 DocVQA pretraining (`B4`) yields statistically flat-to-negative Transfer Gain on TextVQA Official Accuracy at `1%` (`-0.63%, p=0.3583`), `5%` (`-0.54%, p=0.4001`), `10%` (`-0.43%, p=0.5017`), and a statistically significant drop at `25%` (`-2.30%, p=0.0006`). Positive target transfer emerges only at `100%` target supervision (`+4.28%, p=0.0002`).
- `B4`'s large Harmonic Mean advantage (`+5.55%` to `+47.37%`) stems strictly from **source-domain DocVQA retention** inherited from `B2` initialization (`53.77%–58.91%`), not superior low-resource target adaptation.

### 5.2. `NEW_validation` (`3,141` DocVQA / `2,860` TextVQA — Development Diagnostics)

Sources: `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/ebs64_v2/few_shot/*/seed_42/val_metrics.json`.

| TextVQA Fraction (Queries / Images) | `B1` Doc ANLS | `B1` Text Acc | `B1` HM | `B4` Doc ANLS | `B4` Text Acc | `B4` HM | $\Delta$ Text (`B4 - B1`) | $\Delta$ HM (`B4 - B1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1%`** (328 / 208) | 1.26% | 44.65% | 2.45% | 58.70% | 44.07% | 50.34% | `-0.58%` | **`+47.89%`** |
| **`5%`** (1,637 / 1,040) | 11.56% | 47.81% | 18.61% | 57.09% | 47.94% | 52.11% | `+0.13%` | **`+33.50%`** |
| **`10%`** (3,277 / 2,081) | 25.21% | 50.75% | 33.69% | 59.11% | 50.37% | 54.39% | `-0.37%` | **`+20.71%`** |
| **`25%`** (8,191 / 5,202) | 43.52% | 52.56% | 47.62% | 54.47% | 50.77% | 52.56% | `-1.79%` | **`+4.94%`** |
| **`100%`** (32,762 / 20,807) | 44.19% | 53.84% | 48.54% | 57.26% | 58.54% | 57.89% | `+4.70%` | **`+9.35%`** |

## 6. Held-Out `NEW_test` Error Taxonomy (`200/200` Verified) & Slice Highlights

- **Slice Diagnostics (`EVALUATION/ALT_THREE_SPLITS/results/test/slice_diagnostics.md` — `Z0`, `B1–B6`, `B6_soft`, `B3_2ep`, `M1`, `M1_hard`):**
  - `M1` Soft Router excels precisely at domain boundaries: on `sparse_1_15` DocVQA (`N=27`), `M1` reaches **`74.07%`** vs. `M1_hard` **`65.80%`** (`+8.27%`), `B6` `65.80%`, and `B2` `64.72%`; on `medium_16_100` DocVQA (`N=1,087`), `M1` hits **`72.30%`** (exceeding specialist `B2` `71.98%`); and on `dense_gt100` DocVQA (`N=2,557`), `M1` recovers to `63.96%` vs. `B4` `53.98%` and `M1_hard` `60.41%`.
  - On `medium_16_100` dense TextVQA scenes (`N=1,088`), `M1` achieves **`55.52%`** vs. `B1` `51.42%` (`+4.10%`) and `B6` `51.82%` (`+3.70%`).
  - `B4` vs `B1` TextVQA transfer gains peak on `medium_16_100` OCR scenes (`57.40%` vs `51.42%`, `+5.98%`), `where` (`54.33%` vs `44.78%`, `+9.55%`), `how_many_much` (`58.90%` vs `51.10%`, `+7.80%`), and `numeric` (`67.93%` vs `63.51%`, `+4.42%`) questions.
- **Completed Visual `B4` Error Taxonomy (`EVALUATION/ALT_THREE_SPLITS/results/test/error_taxonomy_summary_B4.md`):**
  - **200 / 200** stratified failures visually inspected and confirmed (`100` DocVQA + `100` TextVQA; **`0` unassigned**, `0` auto-preview-only).
  - Offline **Partner Manual Verification Kit** (`EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/`) generated with split blind sheets (`partner_1_tung_110.html` / `partner_2_tai_110.html`, 20 shared overlap samples for Cohen's $\kappa$, mergeable via `summarize_error_taxonomy.py --merge_partner_csvs`).

| Class | Category | DocVQA (`N=100`) | TextVQA (`N=100`) | Total (`N=200`) |
| :---: | :--- | ---: | ---: | ---: |
| **E1** | Optical / Recognition blurring artifacts | 11 (11.0%) | 38 (38.0%) | 49 (24.5%) |
| **E2** | Scene-object context reasoning confusion | 7 (7.0%) | 28 (28.0%) | 35 (17.5%) |
| **E3** | Spatial layout / tabular grid traversal errors | 65 (65.0%) | 2 (2.0%) | 67 (33.5%) |
| **E4** | Formatting / casing / lexical normalization mismatch | 12 (12.0%) | 13 (13.0%) | 25 (12.5%) |
| **E5** | Upstream OCR ceiling omissions | 0 (0.0%) | 4 (4.0%) | 4 (2.0%) |
| **E6** | Ground-truth ambiguity / conflicting annotations | 0 (0.0%) | 11 (11.0%) | 11 (5.5%) |
| **E7** | Token truncation / spatial downsampling limit | 5 (5.0%) | 4 (4.0%) | 9 (4.5%) |

## 7. Artifact Inventory & Remaining Work Before Dec 17 Submission

- **Generated `test` & `validation` Figures (`EVALUATION/ALT_THREE_SPLITS/figures/{test,validation}/`):** All 7 PNGs updated with `Z0`, `B1–B6`, `B6_soft`, `B3_2ep`, `M1`, `M1_hard` (`fig_baseline_grouped_bars.png`, `fig_error_taxonomy_B4.png`, `fig_few_shot_learning_curve.png`, `fig_pareto_tradeoff.png`, `fig_subgroup_breakdown.png`, `fig_training_dynamics.png`, `fig_transfer_vs_forgetting.png`).
- **Qualitative Error Collage & Partner Kit (`EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/`):** `qualitative_examples_E1_to_E7.png`, `all_200_review.html`, `partner_1_tung_110.html`, `partner_2_tai_110.html`, `README_PARTNER_CHECK.md`.
- **Remaining Pre-Submission Tasks (Before Dec 17 Submission):**
  1. *(Optional)* Run partner blind check HTMLs to collect Cohen's $\kappa$.
  2. Run `python DEMO/scripts/update_report_demo.py --remove-wip-header`, refresh Word fields (`Ctrl+A` → `F9`), and export final PDF before Dec 17 submission.
