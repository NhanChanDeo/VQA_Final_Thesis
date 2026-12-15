# CrossVQA Full Project Audit & 5-Day Final Thesis Plan (12 Dec – 17 Dec 2026)

> **Execution Status (Updated 2026-12-15):** **LOCKED IN.** All mandatory and conditional `B1–B6`, `B3_2ep`, and `M1` experiments, Official EvalAI + LOO re-scoring, cluster-level statistical tests (`G=602` / `G=2,537`), `200/200` visual error inspection, `DEMO/` live `Dual-LoRA` integration (`19` models), and `CrossVQA_Report.docx` updates have been completed (see [2026-12-15_CrossVQA_Locked_B1_B6_M1_Status.md](2026-12-15_CrossVQA_Locked_B1_B6_M1_Status.md)). `M2`, `M3`, and `Given-OCR` remain Future Work (unverified prototypes in `TRAIN/src`).

## 1. Executive Project & Report Audit (Current State vs. Instructor's 9 Points)

Auditing the entire workspace and comparing [20261206 - CrossVQAReport.docx](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/20261206%20-%20CrossVQAReport.docx) against the latest [20261208 - 0221 - CrossVQAReport.docx](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/20261208%20-%200221%20-%20CrossVQAReport.docx) confirms that `20261208 - 0221 - CrossVQAReport.docx` (450 paragraphs, 46 tables, 210 `<m:oMath>` nodes, 19 images) is the canonical baseline manuscript (identical in Chapters I–III to `20261206`, with Chapter IV `DEMO/` + 5 live screenshots added).

Below is the technical root-cause audit of all **9 instructor feedback items** across the codebase and report:

| # | Instructor Assessment Point | Current Repo & Report Diagnosis (Root Cause Found) | Priority & Compute Cost |
| :-: | :--- | :--- | :---: |
| **1** | **Prioritize `M1` (`Dual-LoRA + Soft Router`); drop simultaneous `M2`/`M3` expansion** | Implemented in [adapters.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/src/adapters.py) and [run_crossvqa.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/ALT_THREE_SPLITS/scripts/run_crossvqa.py), **0 GPU runs**. **Critical bug caught before running:** (a) [crossvqa_M1_M3.yaml](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/ALT_THREE_SPLITS/configs/crossvqa_M1_M3.yaml#L36) sets `stage1_doc_epochs: 1` (under-budget vs. `B2`'s 2 epochs) instead of directly importing `B2_source_only/best`; (b) unsmoothed binary CE `loss_gate` on 99.81%-separable `pooled_vis` saturates `Softmax(z/1.0)` to `[1, 0]`/`[0, 1]` while `A_scene` starts at zero—collapsing `M1` into `B1` (`~54.7%`, losing `B4`'s `+4.3%` Transfer Gain); (c) `1:1` `PairedDomainDataset` (`2,048` steps) wastes ~50% GPU hours backpropagating through high-res DocVQA pages even though `A_doc` is frozen. | **P0 (Critical)**<br>~10–12 h Colab L4<br>(~5–6 h A100) |
| **2** | **Add Independent Dual-LoRA + Hard Router baseline (`B6`) to prove Soft Router necessity** | Not yet implemented. However, both independent domain LoRAs **already exist** on `gamusa/crossvqa-checkpoints`: `B2` ($A_{\text{doc}}$, 2 ep DocVQA) and `B1` ($A_{\text{scene}}$, 2 ep TextVQA). Offline diagnostic shows Oracle Hard Routing on `(B2, B1)` yields **`67.69%` DocVQA ANLS** (`FR = 0%`) and **`54.68%` TextVQA Official Acc** (`HM = 60.49%`), exposing why Hard Routing on independent LoRAs eliminates forgetting **but achieves `0%` forward Transfer Gain** (`54.68%` vs. `B4`'s `58.96%`) and makes brittle `0/1` switches on dense scene text. | **P0 (Critical)**<br>~1.2 h Colab GPU<br>(router + val/test eval) |
| **3** | **Audit training budget fairness across `B1–B5`, especially `B3` Joint Training** | Confirmed in [02_B3_Joint_MultiDomain_LoRA.ipynb](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/ALT_THREE_SPLITS/notebooks/02_B3_Joint_MultiDomain_LoRA.ipynb#L7554) and `run_card.yaml`: `B3` ran **`epochs = 1` (`1,105` opt steps = 1 ep Doc + 1 ep Text)**. That matches single-stage `B1` (`1,024` steps) and `B2` (`1,186` steps) in **optimizer steps**, but has **50% fewer per-domain exposures and half the cumulative steps** of two-stage `B4` (`2,210` steps) and `B5` (`2,210` steps), confounding `H5`. | **P1 (High)**<br>0 h (audit table) or<br>~9 h A100 / ~19 h L4 (`B3_2ep`) |
| **4** | **Fix Hypothesis `H4` conclusion (few-shot TextVQA transfer is NOT proven)** | In Report `[P0141]`, `H4`'s falsification criterion is flat/negative `TG` on `1%–25%` TextVQA. Actual `NEW_test` `TG` (`B4 - B1`) is `-0.62%` (`1%`), `-0.54%` (`5%`), `-0.43%` (`10%`), and **`-2.30%` (`25%`, $p = 0.0002$)**, turning positive only at `100%` (`+4.28%`). Report `[P0350]`/`[P0375]` improperly claimed `H4` was *"xác nhận có điều kiện"* via Harmonic Mean. `H4` **must be explicitly concluded as REFUTED (Bác bỏ)** on few-shot TextVQA accuracy. | **P0 (Critical)**<br>0 h GPU (Manuscript) |
| **5** | **Revise all pretraining contamination & anti-leakage claims (do NOT infer purity/contamination from `Z0`)** | Report (`[P0128]`, `[P0131]`, `Bảng 1.1`, `2.3.1`, `Bảng 2.6`, `3.2.1`, `Kết quả đạt được`) repeatedly calls `SmolVLM-500M-Base` *"tinh khiết / hoàn toàn sạch"* and `Qwen2-VL-2B` *"đã bị ô nhiễm tiền huấn luyện"* solely from `Z0` scores. Zero-shot scores reflect **headroom / task-format alignment vs. benchmark ceiling saturation**, not verifiable corpus contamination. Inter-split anti-leakage claims must also state exact operational bounds (`ucsf_document_id`, `image_id`, `pHash` $d_H \le 3$). | **P0 (Critical)**<br>0 h GPU (Manuscript) |
| **6** | **Re-verify `TextVQA Accuracy` metric & cluster-level statistical tests by image/document** | **Two code bugs confirmed:**<br>1. [metrics.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/src/metrics.py#L16-L85) only applied `.lower().strip()` (contradicting Report `[P0167]` which claimed punctuation & `a/an/the` stripping!) and divided by `3.0` over all 10 answers instead of official VQA v2 / TextVQA `EvalAIAnswerProcessor` + **10-way Leave-One-Out (LOO)** consensus.<br>2. [evaluate_statistical_suite.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/EVALUATION/ALT_THREE_SPLITS/evaluate_statistical_suite.py#L185-L224) ran **sample-level** sign-flip permutation instead of **cluster-level** sign-flip by `group_key` (`ucsf_document_id` $G=602$ for DocVQA; `image_id` $G=2,537$ for TextVQA), and Report `[P0307]`/`[P0325]` inaccurately stated `image_id` clustering for DocVQA while tables/plots displayed i.i.d. CIs as primary. | **P0 (Critical)**<br>< 1 min CPU<br>(offline JSONL re-score) |
| **7** | **Complete visual analysis of all 200 error samples (144 currently unlabeled)** | [error_taxonomy_200_B4.csv](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/EVALUATION/ALT_THREE_SPLITS/results/test/error_taxonomy_200_B4.csv) has `0` confirmed `error_class_E1_to_E7` entries (`56` rule pre-tags + `144` unassigned). Moreover, `40/56` pre-tags were `E4` formatting mismatches inflated by the unnormalized `metrics.py` function. All 200 test images can be fetched directly from `three-splits` `test-*.parquet` shards for 100% visual verification (`0` unassigned). | **P1 (High)**<br>~2–3 h Local CPU +<br>Visual Inspection |
| **8** | **Clarify completed experiments vs. implemented prototypes vs. unverified methods** | Mở đầu & Chapter II present `M1`, `M2`, `M3`, `InfoNCE`, and `Given-OCR` as full thesis contributions before deferring all of `M1–M3` on page 51 (`[P0342]`). Once `M1` & `B6` complete, `M1` moves to **Completed Empirical Results**, while `M2`, `M3`, and `Given-OCR` must be concisely scoped as **Implemented & Unit-Tested Prototypes (`TRAIN/src`) — Unverified on Full GPU**. | **P1 (High)**<br>0 h GPU (Manuscript) |
| **9** | **Complete work allocation table, abstract, formulas, TOC, lists of figures/tables & formatting (keep `WIP - NOT FINAL` header for now)** | Audit of `20261208 - 0221 - CrossVQAReport.docx` revealed:<br>• **Cover Page `TABLE 01`** mistakenly says *"LUẬN ÁN TỐT NGHIỆP"* and lacks title, student/team names, IDs, major, and advisor.<br>• **Missing `TÓM TẮT` / `ABSTRACT`** and **missing `BẢNG PHÂN CHIA CÔNG VIỆC`** (prose uses singular *"Tôi"* while instructor refers to *"nhóm"*).<br>• Heading 2 trailing-period inconsistency (`1.1` vs `3.2.`), TOC title mismatch (`[P0012]` vs `[P0080]`), and missing page numbers on Lists of Tables/Figures.<br>• Keep `STC – WIP - NOT FINAL` header now; add `--remove-wip-header` flag for Dec 17 final export. | **P1 (High)**<br>0 h GPU (Manuscript) |

---

## 2. User Review Required & Open Questions

> [!IMPORTANT]
> **Timeline Reality Check (5 Days Left: 12 Dec → 17 Dec 2026):**
> Offline metric/statistical fixes (Point 6), 200-sample visual error labeling (Point 7), and all manuscript revisions (Points 4, 5, 8, 9) run **locally on CPU with zero Colab GPU contention**, so they can execute **in parallel** while Colab runs `B6` + `M1`.

Please confirm the following **3 items** before we begin execution:

> [!WARNING]
> **Question 1 — Available Colab / GPU Compute Quota (Dec 12–14) for `M1`, `B6`, and Optional `B3 (2-epoch)`:**
> 1. **Mandatory GPU Queue (`~12–14 h` total on Colab L4, or `~6–7 h` on Colab A100):**
>    - **`B6` (`Independent Dual-LoRA (B2, B1) + Hard Router`)** + **`B6-Soft` (frozen `(B2, B1)` + Soft Router control)**: **~1.5 h** total (reuses HF checkpoints `B2/best` & `B1/best`, trains only the 246K-param visual router on `NEW_train`, evaluates on `NEW_validation` + `NEW_test`).
>    - **`M1` (`Dual-LoRA + Soft Router`)** + **`M1-Hard` (inference-time `argmax` ablation on `M1` weights)**: **~10.5–12.5 h on L4** (imports 2-epoch `B2/best` into frozen $A_{\text{doc}}$ for exact Stage-1 budget parity, warm-starts $A_{\text{scene}} \leftarrow B_2$, trains $A_{\text{scene}}$ + label-smoothed Soft Router for 2 full TextVQA epochs + 25% balanced DocVQA router-anchor stream, then evaluates `M1` Soft vs. `M1` Hard on `validation` & `test`).
> 2. **Optional GPU Run for Point #3 (`B3_2ep` — 2-Epoch Joint Training, `2,210` steps):**
>    - Do you have enough Colab GPU units / a second session (L4 ~19 h or A100 ~9 h) to also run **`B3` for 2 full epochs (`2,210` steps)** so we report **both** `B3 (1 ep, step-matched to B1/B2)` and `B3 (2 ep, exposure-matched to B4/B5/B6/M1)`, **OR** should we preserve all GPU quota strictly for `B6` + `M1` and address Point #3 via a rigorous **Training Budget & Exposure Fairness Analysis** in Chapter III?

> [!IMPORTANT]
> **Question 2 — Team Roster, Work Allocation Table & Cover Page Metadata (Point #9):**
> The report currently uses singular *"Tôi"* (`README.md` lists `Tung Tran`), whereas your instructor's review addresses *"nhóm"* and requests *"Hoàn thiện bảng phân chia công việc"*. Please provide:
> 1. **Team members** (Full Vietnamese names, Student IDs / MSSV, Class/Major, and main role/percentage or chapters owned by each member — or confirm if it is a 1-person vs. multi-person group).
> 2. **Instructor / Advisor full title and name** (e.g., *TS. / ThS. Nguyễn Văn A*) for Cover Page `TABLE 01` and `Lời cảm ơn`.

> [!NOTE]
> **Question 3 — Official TextVQA Accuracy Re-Scoring Across Existing Tables (Point #6):**
> Offline re-scoring of all 14 completed runs on `NEW_test` using the **official VQA v2 / TextVQA `EvalAIAnswerProcessor` + 10-annotator Leave-One-Out (LOO) formula** shifts finetuned scores by only `-0.20%` to `+0.31%` (e.g., `B1: 54.78% → 54.68%`, `B4: 59.16% → 58.96%`, `Z0: 22.63% → 24.08%`) while preserving **100% of model rankings and statistical conclusions** and removing ~30+ artificial formatting false-errors (`E4`). Confirm that we should **standardize all tables, figures, and error sampling on Official EvalAI + LOO TextVQA Accuracy** (with a brief methodological note documenting the alignment with Singh et al., 2019).

---

## 3. Proposed Technical & Manuscript Architecture

```mermaid
flowchart TD
    subgraph P0_Code["Day 1 (Dec 12): Codebase & Metric Upgrades (CPU)"]
        A1["TRAIN/src/metrics.py: Official EvalAI Normalization + 10-Way LOO VQA-Acc"]
        A2["TRAIN/src/adapters.py & trainer.py: PEFT->DualLoRA Branch Import, Soft/Hard Routing Modes, Label-Smoothed Gate Loss"]
        A3["EVALUATION/evaluate_statistical_suite.py: Cluster Block Bootstrap (B=2000) & Cluster Sign-Flip Permutation (R=5000)"]
    end

    subgraph P0_GPU["Day 1–2 (Dec 12–13): Targeted Colab GPU Experiments"]
        G1["B6: Independent Dual-LoRA (B2 + B1) + Hard Router (and B6-Soft control) [~1.5h GPU]"]
        G2["M1: CrossVQA Dual-LoRA (Frozen A_doc=B2, Warm A_scene + Soft Router) [~11h L4]"]
        G3["M1-Hard Inference Ablation + Optional B3 (2-Epoch Exposure-Matched)Eval on NEW_val & NEW_test"]
        G1 --> G2 --> G3
    end

    subgraph P1_Eval["Day 2–3 (Dec 13–14): Parallel Local Visual Audit & Phase D Suite"]
        E1["Fetch 200 NEW_test Failure Images + OCR Overlays -> Complete 200/200 Visual E1–E7 Labels"]
        E2["Re-score All Runs + Regenerate Cluster CIs, Cluster Permutation Tables & 300-dpi Figures"]
    end

    subgraph P1_Doc["Day 4–5 (Dec 15–16): Manuscript Revision & QA (Submit Dec 17)"]
        D1["Reframe Z0 Saturation vs. Contamination (Pt 5) & Refute H4 on Few-Shot TextVQA (Pt 4)"]
        D2["Integrate B6 vs. M1 Results, Budget Fairness Audit (Pt 3) & 3-Tier Prototype Matrix (Pt 8)"]
        D3["Add Cover Page Metadata, Abstract, Work Allocation Table, OMML Equations & TOC Sync (Keep WIP Header)"]
    end

    P0_Code --> P0_GPU
    P0_Code --> P1_Eval
    P0_GPU --> E2
    E1 --> D2
    E2 --> D2
    D1 --> D3
    D2 --> D3
```

---

## 4. Proposed Changes by Component

### Component A: Official TextVQA Metric & Offline JSONL Re-Scorer (Instructor Point #6a)

#### [MODIFY] [metrics.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/src/metrics.py)
- Keep `_normalize_answer(s)` for **DocVQA ANLS** (Mathew et al., 2021 standard: lowercase + trim/collapse whitespace, preserving punctuation/decimals per ICDAR DocVQA protocol).
- Add `normalize_vqa_answer(s)` implementing the official VQA v2 / TextVQA `EvalAIAnswerProcessor` (contraction canonicalization, non-decimal period & punctuation removal, digit-word mapping `none/zero..ten` $\to$ `0..10`, article removal `a`, `an`, `the`).
- Update `compute_vqa_accuracy(prediction, ground_truths, leave_one_out=True)` to compute official 10-annotator Leave-One-Out consensus when `len(ground_truths) > 1`:
  ```python
  def compute_vqa_accuracy(
      prediction: str,
      ground_truths: List[str],
      leave_one_out: bool = True,
  ) -> float:
      pred_clean = normalize_vqa_answer(prediction)
      if not ground_truths:
          return 0.0
      gt_clean = [normalize_vqa_answer(gt) for gt in ground_truths]
      matches = sum(1 for gt in gt_clean if gt == pred_clean)
      if not leave_one_out or len(gt_clean) <= 1:
          return min(matches / 3.0, 1.0)
      total = len(gt_clean)
      return sum(
          min((matches - (1 if gt == pred_clean else 0)) / 3.0, 1.0)
          for gt in gt_clean
      ) / float(total)
  ```

#### [NEW] `EVALUATION/ALT_THREE_SPLITS/rescore_predictions_offline.py`
- Iterates over all existing `preds_{validation,test}_{docvqa,textvqa}.jsonl` and `{val,test}_metrics.json` under `TRAIN/ALT_THREE_SPLITS/runs/smolvlm_500m/`, updates per-sample `vqa_accuracy` (preserving `vqa_accuracy_raw_legacy` for auditability), and updates `val_metrics.json` / `test_metrics.json` in <10 seconds without GPU re-inference.

---

### Component B: `B6` (Independent Dual-LoRA + Hard Router) & `M1` (Dual-LoRA + Soft Router) (Points #1, #2, #3)

#### [MODIFY] [adapters.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/src/adapters.py)
1. **Direct PEFT Single-LoRA Branch Importer (`load_peft_into_branch`):**
   - Map keys from standard PEFT checkpoints (`B2_source_only/best/adapter_model.safetensors` and `B1_target_only/best/adapter_model.safetensors`, pattern `...<layer>.lora_{A,B}.default.weight` or `...<layer>.lora_{A,B}.weight`) directly into `DualLoRALinear.lora_{A,B}_{doc|scene}.weight`, asserting 100% module coverage (`224/224` matrices across 32 layers × 7 projections).
2. **Explicit Routing Modes (`routing_mode: Literal["soft", "hard", "uniform"] = "soft"`):**
   - In `CrossVQADualAdapterModel._projector_hook`:
     - `"soft"`: $w = \text{Softmax}(z / \tau) \in (0, 1)^2$
     - `"hard"`: $w = \text{one\_hot}(\arg\max_k z_k, 2) \in \{(1, 0), (0, 1)\}$
     - `"uniform"`: $w = (0.5, 0.5)$
   - Record per-sample `router_prob_doc` and `router_pred_domain` during `run_evaluation(..., return_details=True)` so `preds_test_{docvqa,textvqa}.jsonl` logs exact routing weights for Chapter III analysis!
3. **Router-Only Trainable Stage (`set_trainable_stage("router_only")`):**
   - Freezes backbone, $A_{\text{doc}}$, and $A_{\text{scene}}$, training only `self.router` (`246,786` params) for `B6` (`Independent Dual-LoRA + Hard Router`) and `B6_soft` (`Independent Dual-LoRA + Soft Router`).

#### [MODIFY] [dataset.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/src/dataset.py) & [trainer.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/src/trainer.py)
- Add `AnchorInterleavedDomainDataset(doc_dataset, scene_dataset, doc_anchor_ratio=0.25, seed=42)` in `TRAIN/src/dataset.py`: iterates through **100% of `scene_dataset` (`32,762` TextVQA samples/epoch)** while interleaving 1 `DocVQA` anchor sample per $K$ TextVQA samples ($K=3$ or $4$), guaranteeing:
  - Exact **2-epoch (`65,524` samples) TextVQA exposure parity** with `B1` and `B4`,
  - Continuous mixed-domain batches for router calibration without doubling wall-clock GPU time on frozen `A_doc` pages.
- Add `gate_label_smoothing: float = 0.0` and automatic inverse class-frequency weighting on `F.cross_entropy(gate_logits.float(), d_ids, weight=gate_class_weights, label_smoothing=self.gate_label_smoothing)` in `CrossVQATrainer` (`TRAIN/src/trainer.py`) so `VisualSoftDomainRouter` remains well-calibrated ($\tau = 1.0$, $\epsilon = 0.08$, $\lambda_{\text{gate}} = 0.05$) rather than collapsing into a brittle step function.

#### [MODIFY] [run_crossvqa.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/ALT_THREE_SPLITS/scripts/run_crossvqa.py), [eval_test_checkpoints.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/ALT_THREE_SPLITS/scripts/eval_test_checkpoints.py), [crossvqa_M1_M3.yaml](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/ALT_THREE_SPLITS/configs/crossvqa_M1_M3.yaml), & [04_M1_M3_CrossVQA_Proposed.ipynb](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/TRAIN/ALT_THREE_SPLITS/notebooks/04_M1_M3_CrossVQA_Proposed.ipynb)
- Add supported experiment keys:
  - **`B6`** (`B6_ind_dual_hard`): Loads `B2/best` $\to A_{\text{doc}}$ + `B1/best` $\to A_{\text{scene}}$ (both frozen), trains visual domain classifier (`router_only`, 1 epoch on `NEW_train`, pure CE $\mathcal{L}_{\text{gate}}$), evaluates with **`routing_mode="hard"`**.
  - **`B6_soft`** (`B6_ind_dual_soft`, fast router ablation): Same frozen `(B2, B1)`, trains router with $\mathcal{L}_{\text{gen}} + 0.05\,\mathcal{L}_{\text{gate}}^{(\epsilon=0.08)}$, evaluates with **`routing_mode="soft"`**.
  - **`M1`** (`M1_dual_lora`): Loads 2-epoch `B2/best` $\to A_{\text{doc}}$ (frozen), warm-starts $A_{\text{scene}} \leftarrow B_2$, trains `scene_only_frozen_doc` + Soft Router for 2 TextVQA epochs (`doc_anchor_ratio=0.25`, `lambda_gate=0.05`, `gate_label_smoothing=0.08`), selects `best/` by validation `harmonic_mean`, and evaluates on `NEW_validation` & `NEW_test` under both **`routing_mode="soft"` (`M1`)** and **`routing_mode="hard"` (`M1_hard`)**.
- Update `04_M1_M3_CrossVQA_Proposed.ipynb` default queue from `EXPS = ["M2", "M1"]` to **`EXPS = ["B6", "M1"]`**, followed automatically by `eval_test_checkpoints.py --exps B6 M1 M1_hard --eval_split test` in the same Colab session so results sync directly to HF Hub, Google Drive, and GitHub!

---

### Component C: Cluster-Level Statistical Suite & Thesis Figures (Instructor Point #6b)

#### [MODIFY] [evaluate_statistical_suite.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/EVALUATION/ALT_THREE_SPLITS/evaluate_statistical_suite.py), [_eval_common.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/EVALUATION/ALT_THREE_SPLITS/_eval_common.py), & [generate_thesis_figures.py](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/EVALUATION/ALT_THREE_SPLITS/generate_thesis_figures.py)
- Register `B6`, `B6_soft`, `M1`, and `M1_hard` (plus `B3_2ep` if run) in `EXP_FOLDER_MAP` and `EXP_COLORS`.
- Add **`cluster_paired_permutation_test(scores_a, scores_b, sample_ids, manifest_lookup, n_permutations=5000)`**:
  - Aggregates sample differences $d_i = s_{A,i} - s_{B,i}$ into atomic cluster totals $D_g = \sum_{i \in C_g} d_i$ grouped by `group_key` (`ucsf_document_id` for DocVQA, $G=602$ on `NEW_test`; `image_id` for TextVQA, $G=2,537$ on `NEW_test`).
  - Draws cluster-level Rademacher signs $\xi_g \in \{-1, +1\}$ across $G$ clusters so correlated questions on the same document/image always flip together.
- Promote **Cluster Block Bootstrap 95% CIs (`B = 2,000`)** and **Cluster Paired Permutation $p$-values (`R = 5,000`)** to the **primary** reported CIs, error bars, and significance tests across `main_results_table.{md,tex}`, `few_shot_table.{md,tex}`, `pairwise_significance_{docvqa,textvqa}.csv`, and all plots in `generate_thesis_figures.py` (retaining sample-level CIs in `statistical_summary.json` for reference).
- Add a new publication figure **`fig_router_gate_distribution.png`** plotting `M1`'s Soft Router weight distribution $w_{\text{doc}}(h_{\text{vis}})$ across domains and OCR-density strata (`sparse_1_15` vs. `medium_16_100` vs. `dense_gt100`) alongside `B6` (Hard) vs. `M1-Hard` vs. `M1` (Soft) accuracy gains.

---

### Component D: Complete 200/200 Visual Error Taxonomy Inspection (Instructor Point #7)

#### [NEW] `EVALUATION/ALT_THREE_SPLITS/export_error_visual_sheets.py`
- Streams/reads only the 200 target `sample_id` rows from `gamusa/docvqa-canonical@three-splits` (`test`) and `gamusa/textvqa-canonical@three-splits` (`test`) via PyArrow predicate pushdown, saving local visual inspection cards (image + `[0, 1000]` OCR bounding boxes + question + ground truths + predictions from `B1`, `B2`, `B4`, `B6`, `M1`) under an untracked local cache `EVALUATION/ALT_THREE_SPLITS/.cache/error_cards_200/`.
- Visually inspect **all 200 samples (`100` DocVQA + `100` TextVQA)**—both verifying pre-tagged rows and classifying every single remaining `E1` (optical/blur/handwriting), `E2` (scene-object/semantic reasoning), `E3` (2D layout/table row-column hop), `E4`–`E7` case—populating 100% of `error_class_E1_to_E7` and concise diagnostic `notes` in `EVALUATION/ALT_THREE_SPLITS/results/test/error_taxonomy_200_B4.csv`.
- Re-run `summarize_error_taxonomy.py` **without `--use_suggested_preview`** so `Confirmed labels = 200/200` (`Unassigned = 0`), and generate a 4-panel qualitative visual figure `fig_qualitative_case_studies.png` showing real error modes and `B4`/`B6` $\to$ `M1` recovery cases for Section `3.3.1`.

---

### Component E: Thesis Report Overhaul (`20261208 - 0221 - CrossVQAReport.docx` $\to$ New Timestamped `.docx`, Points #3, #4, #5, #8, #9)

#### [NEW] `EVALUATION/ALT_THREE_SPLITS/update_thesis_report_final_prep.py`
Following `.agents/rules/generate-doc-file.md` strictly (`python-docx` + `lxml`, `Times New Roman` 13pt body / 18-16-14-13pt native headings / 12pt unshaded tables / native `<m:oMath>` & `<m:oMathPara>` Cambria Math equations / relative paths only / **preserving `STC – WIP - NOT FINAL` header by default** with optional `--remove-wip-header` flag for Dec 17):

1. **Front Matter, Cover Pages, Abstract & Work Allocation (Point #9):**
   - Fix Cover Page `TABLE 00` & `TABLE 01` (`"ĐỒ ÁN TỐT NGHIỆP ĐẠI HỌC"`, full Vietnamese thesis title, student/team roster & MSSV, faculty/major, advisor name).
   - Harmonize `LỜI CAM ĐOAN` & `LỜI CẢM ƠN` pronouns (*"Nhóm sinh viên"* if group, *"Tôi"* if individual) and insert **`BẢNG PHÂN CHIA CÔNG VIỆC`** (detailed task breakdown, modules, chapters, and completion status per member) + **`TÓM TẮT ĐỒ ÁN` / `ABSTRACT`** (Vietnamese & English, 250–350 words + keywords).
   - Unify `DANH MỤC THUẬT NGỮ VÀ CHỮ VIẾT TẮT` heading with TOC, remove stray trailing dots on Heading 2 titles (`3.2.`, `3.3.`, `3.4.`, `4.1.`, `4.2.`, `4.3.`), and synchronize `MỤC LỤC`, `DANH MỤC BẢNG BIỂU`, and `DANH MỤC HÌNH VẼ`.
2. **Mathematical Formulas Audit (`<m:oMath>` / `<m:oMathPara>`, Point #6 & #9):**
   - Update **Eq. `(1.1)`** to the exact 10-annotator Leave-One-Out `VQA_Acc` formula with explicit definition of `EvalAI` `norm(·)`.
   - Add numbered OMML equations in Section `2.3.2` for **Hard Routing (`B6`)** vs. **Temperature-Scaled Soft Gating (`M1`)** and **Label-Smoothed Router Cross-Entropy $\mathcal{L}_{\text{gate}}^{(\epsilon)}$**.
   - Add numbered OMML equations in Section `3.2` for **Cluster-Level Block Bootstrap** and **Cluster-Level Paired Sign-Flip Permutation Test** over atomic groups $C_g$ (`ucsf_document_id` / `image_id`).
3. **Methodological De-Contamination & Anti-Leakage Calibration Sweep (Point #5):**
   - Replace all overstated contamination/purity claims across `Mở đầu`, `1.2.3`, `Bảng 1.1`, `2.3.1`, `Bảng 2.6`, `3.2.1`, `3.4`, and `Kết quả đạt được`:
     - Rename `2.3.1` to *"2.3.1 Lựa chọn mô hình nền tảng SmolVLM-500M-Base và đánh giá biên độ thích nghi Zero-Shot (Z0)"* and `3.2.1` to *"3.2.1 Đánh giá điểm neo Zero-Shot (Z0) và phân tích khoảng cách miền tiềm ẩn"*.
     - Explicitly note that **zero-shot accuracy cannot prove pretraining data purity or test contamination** (due to prompt-alignment sensitivity in `-Base` models vs. broad OCR pretraining in `Qwen2-VL-2B`), justifying `SmolVLM-500M-Base` strictly on **adaptation headroom** (`0.84%` vs. `94.58%` ceiling saturation) and **pure 16-bit GPU efficiency**.
     - Scope all `ALT_THREE_SPLITS` anti-leakage statements to the verified invariants: zero cross-split `ucsf_document_id` / `image_id` / `question_id` overlap and zero perceptual near-duplicates within Hamming threshold $d_H \le 3$ (`pHash` 64-bit).
4. **Scope Clarity, `M1` vs. `B6` Integration, Budget Fairness & `H4` Refutation (Points #1, #2, #3, #4, #8):**
   - **Chapter II (`2.3.2`):** Focus primary design on **`B6` (Independent Dual-LoRA + Hard Router)** vs. **`M1` (Dual-LoRA + Visual Soft Router)**; condense `M2` (`MK-MMD`/`InfoNCE`) and `M3` (`Curriculum Homography`) into a clearly labeled subsection *"2.3.2.3 Các mô-đun mở rộng nguyên mẫu trong khung CrossVQA (M2, M3 — Đã cài đặt mã nguồn, định hướng kiểm chứng tiếp theo)"*.
   - **Chapter III (`3.1` & `3.2`):**
     - Insert **3-Tier Research Status Matrix Table** (Completed Empirical Benchmarks vs. Implemented/Unit-Tested Prototypes vs. Unverified Future Extensions — Point #8).
     - Insert **Training Budget Fairness Table** (`B1–B6`, `M1`: per-domain epochs, total samples processed, optimizer steps, trainable/active LoRA params — Point #3) and discuss `B3` step-matched vs. exposure-matched fairness.
     - Integrate **`B6`, `M1-Hard`, and `M1`** into `Bảng 3.2`, `Bảng 3.3`, `Bảng 3.4`, `Bảng 3.5`, `Bảng 3.7`, and `Hình 3.2–3.7` + new `Hình 3.8` (Router Gate Analysis).
     - Rewrite Section `3.2.3.2`, `3.4`, and `Kết quả đạt được` to **explicitly state that Hypothesis `H4` is REFUTED (Bác bỏ)** on few-shot TextVQA accuracy (`1%–25%`), analyzing why cross-domain sequential transfer requires sufficient target updates (>25% data) to overcome the 2D-to-3D representation transition dip while preserving dual-domain Harmonic Mean via `B2` source retention.
   - **Section `3.3.1`:** Replace preliminary `144`-unassigned Table 3.8 & Figure 3.8 with the **completed `200/200` visually verified `E1–E7` error taxonomy** + concrete qualitative image case studies.

---

## 5. 5-Day Execution Schedule (12 Dec – 17 Dec 2026)

| Date | Track 1: Code & Colab GPU (`TRAIN/`) | Track 2: Offline Stats, Visual Audit & Report (`EVALUATION/` & `.docx`) |
| :---: | :--- | :--- |
| **Day 1**<br>**Sat 12 Dec** | Implement `metrics.py`, `adapters.py` (`load_peft_into_branch`, `hard`/`soft`), `AnchorInterleavedDomainDataset`, `run_crossvqa.py`; pass CPU pytest; **launch `B6` (~1.5h) + `M1` (~11h L4) on Colab** | Run `rescore_predictions_offline.py` on existing 14 runs; implement cluster permutation test; fetch 200 `NEW_test` failure images & begin visual `E1–E7` labeling |
| **Day 2**<br>**Sun 13 Dec** | Finish `M1` training + run `eval_test_checkpoints.py` for `B6`, `M1`, `M1_hard` on `NEW_validation` & `NEW_test` *(+ optional `B3_2ep` if GPU quota permits)* | Complete **200/200 visual `E1–E7` annotations** in `error_taxonomy_200_B4.csv` + select 4 qualitative comparison examples (`B1`, `B2`, `B4`, `B6`, `M1`) |
| **Day 3**<br>**Mon 14 Dec** | Sync final `M1` & `B6` checkpoints + `run_card.yaml` + `preds_test_*.jsonl` from HF Hub / Colab to repo | Run full Phase D offline suite (`evaluate_statistical_suite.py`, `slice_error_analysis.py`, `summarize_error_taxonomy.py`, `generate_thesis_figures.py`, `CROSSVQA_RESULTS_TO_DATE.md`) |
| **Day 4**<br>**Tue 15 Dec** | Optional: register `B6` & `M1` in `DEMO/` if live demo update is desired | Run `update_thesis_report_final_prep.py` -> generate timestamped `CrossVQAReport.docx` (Points 1–9 complete, `STC – WIP - NOT FINAL` header retained) |
| **Day 5–6**<br>**16–17 Dec** | Freeze repository & verify reproducibility checksums | Proofread all equations/tables/TOC page numbers (`Ctrl+A, F9` in Word), review with team/instructor, strip `WIP - NOT FINAL` header & **submit Final Thesis (17 Dec)** |

---

## 6. Verification Plan

### Automated Tests & Structural Checks
1. **Training & Adapter Unit Tests (Offline CPU):**
   ```powershell
   pytest TRAIN/tests/test_pipeline_smoke.py -q
   ```
   *(Extended with new tests for: Official `EvalAI` + 10-way LOO `compute_vqa_accuracy`, `load_peft_into_branch` bit-exact equivalence with single-branch PEFT output when $w = [1, 0]$, `routing_mode="hard"` vs. `"soft"`, `AnchorInterleavedDomainDataset` epoch length & class weights, and `cluster_paired_permutation_test` cluster invariance).*
2. **Evaluation & Taxonomy Integrity Checks:**
   - Assert `unlabeled_n == 0` and `confirmed_n == 200` in `summarize_error_taxonomy.py` output on `EVALUATION/ALT_THREE_SPLITS/results/test/error_taxonomy_200_B4.csv`.
   - Assert `cluster_bootstrap_enabled == True` and cluster counts `n_clusters == 602` (DocVQA `NEW_test`) and `n_clusters == 2537` (TextVQA `NEW_test`) in `EVALUATION/ALT_THREE_SPLITS/results/test/statistical_summary.json`.
3. **DOCX XML & Rule Compliance Validator:**
   - Verify generated `.docx` contains valid `<m:oMath>` and `<m:oMathPara>` Cambria Math XML nodes, `0` stale strings (`"tinh khiết"`, `"hoàn toàn sạch"`, `"đã bị ô nhiễm"`, `"Chưa gán"`, `"xác nhận có điều kiện"`, `"LUẬN ÁN TỐT NGHIỆP"`), `Times New Roman` styling per `.agents/rules/generate-doc-file.md`, and preserves header `'STC – WIP - NOT FINAL'` until final release.

### Manual Verification
1. Open the generated `YYYYMMDD - HHMM - CrossVQAReport.docx` in Microsoft Word, press `Ctrl+A` then `F9` to refresh automatic TOC page numbers, and visually verify Cover Pages, `Bảng phân chia công việc`, `Tóm tắt`, OMML equations, and updated 300-dpi figures.
2. Review the 4-panel visual error case study figure and `error_taxonomy_200_B4.csv` annotations before freezing the final submission copy on **17 Dec 2026**.
