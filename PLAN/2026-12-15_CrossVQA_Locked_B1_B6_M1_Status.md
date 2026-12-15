# CrossVQA — Final Locked-In Pipeline Status (`Z0`, `B1–B6`, `B3_2ep`, `M1`)

- **Date:** `2026-12-15` | **Backbone:** `HuggingFaceTB/SmolVLM-500M-Base` (`smolvlm_500m`, `seed=42`)
- **HF Hub Repo:** `gamusa/crossvqa-checkpoints` (`alt_three_splits/ebs64_v2/smolvlm_500m` + `ebs64_v2_b3_2ep`; `172` files, `1,868.01 MB`, last modified `2026-12-13 19:33:21+00:00`)

---

## 1. Locked-In Scope Across All Folders

1. **`TRAIN/` (`11` Main + `8` Few-Shot Complete):**
   - **Zero-Shot & Domain Gap (`Z0`):** Verified strictly on `smolvlm_500m` & `NEW_validation` (`RKHS MMD = 0.916774`, 5-fold Linear Probe `99.56%`, $d_A = 1.982366$).
   - **Baselines (`B1–B5`, `ebs64_v2`):** `B1` (Text 2 ep), `B2` (Doc 2 ep), `B3` (Joint 1 ep, `1,105` steps), `B4` (Seq Doc→Text), `B5` (Rev Text→Doc).
   - **Exposure-Matched Joint Upper Bound (`B3_2ep`, `ebs64_v2_b3_2ep`):** Completed 2 full epochs (`2,212` steps, `l4_24gb`, peak VRAM `13.50 GB`, final/min loss `0.4949 / 0.2737`), achieving `71.73%` DocVQA ANLS / `59.18%` TextVQA Acc / **`64.85%` HM** on `NEW_test`.
   - **Dual-LoRA Baselines & Proposed Method (`B6`, `B6_soft`, `M1`, `M1_hard`):** Completed via `04_M1_M3_CrossVQA_Proposed.ipynb`; `M1` reaches **`61.05%` HM** (`66.50%` DocVQA ANLS, `FR = +1.19% p=0.0634` n.s.; `56.43%` TextVQA Acc, `TG = +1.75% p=0.0096`), outperforming `B6` (`57.74%` HM) and `M1_hard` (`59.67%` HM).
   - **Few-Shot Scaling (`1%–25%`):** `B1_pct_{01,05,10,25}` & `B4_pct_{01,05,10,25}` evaluated on `NEW_validation` & `NEW_test`, **refuting Hypothesis H4** on low-resource TextVQA transfer (`-0.63%` to `-2.30%`).

2. **`EVALUATION/` (Offline Re-Scoring, Cluster Statistics & `200/200` Error Taxonomy):**
   - All `11` main + `8` few-shot runs re-scored with Official `EvalAIAnswerProcessor` + 10-way Leave-One-Out TextVQA Accuracy (`TRAIN/src/metrics.py`).
   - Cluster-level Block Bootstrap (`B=2,000`) & Paired Sign-Flip Permutations (`P=5,000`) grouped by `ucsf_document_id` ($G=602$ test / $421$ val) and `image_id` ($G=2,537$ test / $1,775$ val).
   - Completed `200/200` visual error inspection (`0` unassigned) + blind HTML Partner Review Kit (`error_review_kit/`).

3. **`DEMO/` (`19` Live Models Including Dual-LoRA & Router Weights):**
   - Single-backbone PEFT adapter hot-swapping (`14` standard LoRAs + `Z0`) + isolated `_dual_backbone` `DualLoRAModel` inference (`B6`, `B6_soft`, `M1`, `M1_hard`) surfacing live `[w_doc, w_scene]` router weights in Gradio UI (`Tabs 1–4`) & FastAPI REST (`/v1/predict`, `/v1/compare`, `/v1/models`, `/v1/benchmark`).

4. **`CrossVQA_Report.docx` (`WIP` Until Dec 17 Final Export):**
   - Updated to reflect all 9 instructor review items, `B3_2ep` fairness resolution, `B6`/`M1` empirical gains, `H4` refutation, Official EvalAI/LOO & cluster statistics, `200/200` error taxonomy, and fresh `DEMO/` screenshots.

---

## 2. Explicit Future Work Boundaries (Unverified GPU Prototypes)

The following components are **implemented and unit-tested in `TRAIN/src/` (`test_pipeline_smoke.py`) only**, with zero full-scale GPU runs, and remain explicitly scoped as **Future Work**:
- **`M2` (`TRAIN/src/losses.py`):** `ProjectorAlignmentAdapter` (`rank=64`) + `MultiKernelRBFMMDLoss` / `CrossDomainInfoNCELoss` + FIFO `FeatureQueue`.
- **`M3` (`TRAIN/src/augmentations.py`):** `CurriculumPseudoDomainTransform` (perspective homography, directional shadow, optical blur/JPEG curriculum).
- **`Track B` (`Given-OCR`):** Prompt-injected oracle OCR conditioning (`--include_ocr`).
- Multi-seed replications (`123`, `999`) and secondary backbones (`smolvlm_base`, `qwen2_vl_2b` fine-tuning).
