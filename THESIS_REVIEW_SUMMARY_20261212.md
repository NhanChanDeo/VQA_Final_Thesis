# CrossVQA — Thesis Review, Code/Report Sync & Submission Summary (Dec 12, 2026)

- **Branch / Remote:** `main` (`origin/main` updated through `B1–B6`, `B3_2ep`, `M1`, `M1_hard` Colab runs, statistical evaluation, and live `DEMO/` Dual-LoRA sync)
- **HF Hub Checkpoint Repo:** `gamusa/crossvqa-checkpoints` (`alt_three_splits/{ebs64_v2,ebs64_v2_b3_2ep}/smolvlm_500m`, `172` files, `1,868.01 MB`, last modified `2026-12-13 19:33:21+00:00`)
- **Target Submission Deadline:** `2026-12-17`

---

## 1. Summary of Completed Changes (9 Instructor Assessment Points)

| # | Instructor Assessment Point | Final Status & Verified Quantitative Evidence |
| :-: | :--- | :--- |
| **1** | Prioritize **M1** (`Dual-LoRA + Soft Router`); drop simultaneous **M2/M3** GPU expansion | **Completed on Colab L4 (`9.87 h`, `1,280` opt steps, `13.40 GB` peak VRAM)** with warm-started `A_doc <- B2`, `1:4` `AnchorInterleavedDomainDataset`, `lambda_gate=0.05`, `gate_label_smoothing=0.08`, `[2.0, 0.5]` weights. On held-out `NEW_test`, **`M1` achieves #1 Harmonic Mean = `61.05%`** (`66.50%` DocVQA ANLS, `FR = +1.19% p=0.0634` vs `B2` [n.s.]; `56.43%` TextVQA Official Acc, `TG = +1.75% p=0.0096` vs `B1`). `M2`/`M3` remain unit-tested prototypes only. |
| **2** | Add **Independent Dual-LoRA + Hard Router** baseline (**B6**) | **Completed on Colab L4 (`0.60 h`, `200` micro-batches = `50` router opt steps, `15.64 GB`)** + `B6_soft` & `M1_hard` ablations. On `NEW_test`, `B6` achieves `63.55%` DocVQA / `52.90%` TextVQA / `57.74%` HM (`B6_soft`: `57.77%` HM), confirming independent LoRAs lose forward transfer (`-1.78% p=0.0070` vs `B1`). Comparing `M1` (`66.50%` Doc / `61.05%` HM) vs `M1_hard` (`63.47%` Doc / `59.67%` HM) proves **`+3.04%` DocVQA (`p=0.0002`)** comes directly from continuous soft routing. |
| **3** | Audit training budget fairness (`B1–B5`, esp. **B3**) | Audited in **Bảng 3.2** of `CrossVQA_Report.docx` AND **completed `B3_2ep`** (`ebs64_v2_b3_2ep`, 2 epochs / `2,212` steps = exposure-matched to `B4`/`B5`): Joint Training rises from `57.58%` (`B3` 1 ep) to **`64.85%` HM** (`71.73%` DocVQA / `59.18%` TextVQA, `p=0.0002`), serving as the **Full-Data Joint Upper Bound** when simultaneous full retraining is allowed. |
| **4** | Fix Hypothesis **H4** conclusion | Explicitly concluded **H4 is REFUTED (`BÁC BỎ`)** on few-shot TextVQA accuracy (`-0.63% p=0.3583` at `1%`, `-0.54% p=0.4001` at `5%`, `-0.43% p=0.5017` at `10%`, `-2.30% p=0.0006` at `25%`), distinguishing flat/negative target transfer from `B4`'s Harmonic Mean retention via `B2`. |
| **5** | Revise pretraining contamination/purity & anti-leakage claims | Removed `"tinh khiết"`, `"ô nhiễm"`, `"chưa nhiễm"` claims inferred from `Z0`; re-ran `00_Z0_ZeroShot_and_DomainGap.ipynb` strictly on `smolvlm_500m` & `NEW_validation` (`0.68%` Doc ANLS / `23.70%` Text Acc; `RKHS MMD = 0.9168`, `99.56%` probe, `d_A = 1.9824`); bounded anti-leakage to checked `ucsf_document_id`, `image_id`, and `pHash` ($d_H \le 3$). |
| **6** | Re-verify TextVQA Accuracy & cluster-level statistics | Fixed `TRAIN/src/metrics.py` & `DEMO/core/metrics_bridge.py` (`EvalAIAnswerProcessor` + 10-way LOO); updated OMML Eq. `(1.1)` and Cluster Eq. `(3.1)–(3.2)`; re-scored all `19` run directories across `Z0`, `B1–B6`, `B6_soft`, `B3_2ep`, `M1`, `M1_hard`, and few-shot runs with cluster bootstrap CIs & cluster permutations ($G=602$ DocVQA, $G=2,537$ TextVQA); regenerated all 7 Ch. 3 figures + `slice_diagnostics`. |
| **7** | Complete visual analysis of **200/200** error samples + partner check | Completed `200/200` visual inspection (`0` unassigned: `E1: 49`, `E2: 35`, `E3: 67`, `E4: 25`, `E5: 4`, `E6: 11`, `E7: 9`), embedded **Hình 3.9**, and built offline Partner Blind Review Kit (`EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/`). |
| **8** | Clarify completed vs. conditional vs. prototype methods | Updated **Bảng 3.7** in `CrossVQA_Report.docx` & Section 1 in `CROSSVQA_RESULTS_TO_DATE.md`: Tier 1 = `Z0`, `B1–B6`, `B6_soft`, `B3_2ep`, `M1`, `M1_hard`, `Few-Shot`, `200/200 Error`, `DEMO/` (`19` live models including Dual-LoRA); Tier 3 (Future Work) = `M2`, `M3`, `Given-OCR`, `InfoNCE` code prototypes only. |
| **9** | Roster, work split, abstract, formatting, WIP header | Updated `DEMO/scripts/update_report_demo.py` and rebuilt `CrossVQA_Report.docx` with final `B6`/`M1` tables, pairwise tests, slice diagnostics, updated `Z0` validation stats, hardware table (**Bảng 3.5**), updated abstracts & conclusions, and `STC – WIP - NOT FINAL` header preserved until final Dec 17 export (`--remove-wip-header`). |

---

## 2. Final Checklist Before Dec 17, 2026 Submission

1. **Partner Blind Error Check (Optional $\kappa$):** Open `partner_1_tung_110.html` and `partner_2_tai_110.html` in `EVALUATION/ALT_THREE_SPLITS/results/test/error_review_kit/` and run `summarize_error_taxonomy.py --merge_partner_csvs` if collecting inter-annotator Cohen's $\kappa$.
2. **Dec 15 Update (`B3_2ep` + `DEMO/` Dual-LoRA Lock-In):** `B3_2ep` (`2,212` steps) is completed & integrated across `EVALUATION/`, `DEMO/`, `CROSSVQA_RESULTS_TO_DATE.*`, and `CrossVQA_Report.docx`; `DEMO/` now executes all `19` models including live `Dual-LoRA` (`B6`, `B6_soft`, `M1`, `M1_hard`) and surfaces router weights.
3. **Final Export on Dec 17:**
   - Run `python DEMO/scripts/update_report_demo.py --remove-wip-header`
   - Open `CrossVQA_Report.docx` in Microsoft Word, press `Ctrl+A` then `F9` (update TOC/table/figure page numbers), verify layout, and export PDF.
