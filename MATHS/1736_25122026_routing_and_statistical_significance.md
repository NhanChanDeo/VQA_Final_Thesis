# CrossVQA Notes: Visual Soft Domain Routing & Statistical Significance Testing

**Date:** 2026-12-25  
**Scope:** `SmolVLM-500M-Base`, `seed=42`, `ALT_THREE_SPLITS`, `ebs64_v2`  
**Code References:** `TRAIN/src/adapters.py`, `TRAIN/src/trainer.py`, `TRAIN/ALT_THREE_SPLITS/configs/crossvqa_M1_M3.yaml`, `EVALUATION/ALT_THREE_SPLITS/evaluate_statistical_suite.py`, `CROSSVQA_RESULTS_TO_DATE.md`, `DEMO/core/engine.py`

---

## Part 1: Visual Soft Domain Routing (Done Routed Models: `B6`, `B6_soft`, `M1`, `M1_hard` & `Oracle`)

> **Scope Note (Completed Runs):** Single-adapter / zero-shot runs (`Z0`, `B1–B5`, `B3_2ep`) do **not** use routing. Only four learned models (`B6`, `B6_soft`, `M1`, `M1_hard`) and two ground-truth references (`Oracle(B2, B1)`, `Oracle(B5, B4)`) use routing.

### 1.1 Theoretical Intuition

1. **The Cross-Domain Dilemma:**
   - **Sequential Single-LoRA (`B2 -> B4`):** Adapting a DocVQA-trained LoRA (`B2`) onto TextVQA yields positive **Transfer Gain** (`+4.28%` on TextVQA), but causes severe **catastrophic forgetting** on DocVQA (`67.69 -> 58.62`, Forgetting Rate `FR = +9.07%`).
   - **Independent Specialists (`B2` + `B1`):** Keeping separate adapters prevents forgetting, but blocks positive cross-domain transfer and requires an external **Oracle** at test time to select the domain adapter.
2. **Pre-Decoding Visual Gating (Mixture-of-LoRA-Experts):**
   - Before the `SmolLM2` decoder generates answer tokens, the frozen visual projector already encodes global visual layout (2D dense document/table structure vs. 3D natural scene).
   - A lightweight router inspects this pooled visual representation once per forward pass and predicts domain weights $(w_{\text{doc}}, w_{\text{scene}}) \in [0, 1]^2$ with $w_{\text{doc}} + w_{\text{scene}} = 1$.
3. **Soft vs. Hard Routing:**
   - **Hard routing** (`argmax` one-hot) acts as a discrete switch: any misclassification on borderline samples (e.g., receipts, text-dense signage) routes `100%` through the wrong expert.
   - **Soft routing** (`softmax(logits / tau)`) forms a continuous convex combination of both LoRA deltas at every adapted linear layer, tolerating boundary uncertainty while preserving document-layout and scene-text priors simultaneously.

---

### 1.2 Exact Implementation in CrossVQA

1. **Visual Hook & Pooling (`TRAIN/src/adapters.py`):**
   - `_projector_hook` registers a PyTorch forward hook on `model.connector` (the frozen Pixel-Shuffle projector outputting `960-d` tokens).
   - `_extract_idefics3_tile_counts` and `_pool_visual_tokens` filter padding tiles in variable-tile batches and mean-pool across valid visual tokens per sample to produce `pooled_vis` of shape `(B, 960)`.
2. **Router Head (`VisualSoftDomainRouter` in `TRAIN/src/adapters.py`):**
   $$\text{logits} = W_2 \, \text{Dropout}_{0.1}\!\Big(\text{GELU}\big(W_1 \, \text{LayerNorm}(\text{pooled\_vis}) + b_1\big)\Big) + b_2 \in \mathbb{R}^{B \times 2}$$
   $$[w_{\text{doc}}, w_{\text{scene}}] = \text{Softmax}\!\left(\frac{\text{logits}}{\tau}\right), \qquad \tau = 1.0$$
   with `in_dim = 960` and `hidden_dim = 256`.
3. **Dual-LoRA Injection (`DualLoRALinear` in `TRAIN/src/adapters.py`):**
   All 7 linear projection types inside `SmolLM2` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) are wrapped with two parallel rank-16 LoRA branches ($\Delta W_{\text{doc}}, \Delta W_{\text{scene}}$) with scaling $\frac{\alpha}{r} = \frac{32}{16} = 2.0$ and `lora_dropout = 0.05`:
   $$\Delta W_{\text{branch}}(x) = \frac{\alpha}{r}\, B_{\text{branch}}\!\big(A_{\text{branch}}(\text{Dropout}(x))\big), \qquad y = W_0 x + w_{\text{doc}} \cdot \Delta W_{\text{doc}}(x) + w_{\text{scene}} \cdot \Delta W_{\text{scene}}(x)$$
   `_expand_gate_column` aligns `[B, 1]` gate weights across 2D, 3D (`[B, T, D]`), or flattened (`[B*K, D]`) activations; if `DualLoRAContext.gate_weights` is `None`, it defaults to `[0.5, 0.5]`.
   Routing modes (`set_routing_mode`):
   - `"soft"`: uses `gate_weights` directly.
   - `"hard"`: converts `gate_logits.argmax(dim=-1)` into one-hot `[1, 0]` or `[0, 1]`.
   - `"uniform"`: forces `[0.5, 0.5]`.
   - `_forced_domain_ids` (override): forces one-hot `[1, 0]` or `[0, 1]` for ground-truth domain routing.

4. **Training Regimes in Scope (`TRAIN/ALT_THREE_SPLITS/configs/crossvqa_M1_M3.yaml` & `TRAIN/src/trainer.py`):**

| Aspect | `B6` / `B6_soft` (Baseline) | `M1` / `M1_hard` (Proposed) |
| :--- | :--- | :--- |
| **LoRA Initialization** | `doc <- B2`, `scene <- B1` (independent) | Stage 1: `doc <- B2`; Stage 2: `scene` warm-started from `doc` |
| **Trainable Parameters** | `train_router_only: true` (1 epoch, max 200 steps) | Stage 2: `doc` frozen; `scene` + `router` trained jointly (2 epochs) |
| **Stage 2 Data Mix** | Router-only calibration | TextVQA interleaved with DocVQA anchors (`doc_anchor_ratio: 0.25`) |
| **Total Loss** | $\mathcal{L}_{\text{gate}}$ (`lambda_gate: 1.0`, `label_smoothing: 0.0`) | $\mathcal{L}_{\text{VQA}} + \lambda_{\text{gate}}\mathcal{L}_{\text{gate}}$ (`lambda_gate: 0.05`, `label_smoothing: 0.08`, `class_weights: [2.0, 0.5]`) |

   **Weighted, Label-Smoothed Gate Cross-Entropy ($\mathcal{L}_{\text{gate}}$):**
   With ground-truth domain label $y_i \in \{0:\text{doc},\; 1:\text{scene}\}$, predicted softmax probabilities $p_i = \text{Softmax}(\text{logits}_i)$, class weights $w = [w_0, w_1] = [2.0, 0.5]$, and smoothing $\epsilon = 0.08$:
   $$q_{i,c} = (1 - \epsilon)\,\mathbb{I}[c = y_i] + \frac{\epsilon}{2}, \qquad \ell_i = -\sum_{c \in \{0, 1\}} w_c\, q_{i,c} \log p_{i,c}$$
   computed via `F.cross_entropy(gate_logits.float(), d_ids, weight=g_weight, label_smoothing=gate_label_smoothing)` (mean-reduced with PyTorch weight normalization across the batch).
   - `gate_class_weights: [2.0, 0.5]` counteracts the ~1:3 DocVQA-to-TextVQA imbalance caused by `doc_anchor_ratio: 0.25`.
   - `gate_label_smoothing: 0.08` prevents logit saturation and keeps soft probabilities calibrated.
   - *(Note: `Oracle(B2, B1)` and `Oracle(B5, B4)` have no learned router—they evaluate `B2`/`B5` on DocVQA and `B1`/`B4` on TextVQA. `M2`, `M3`, and `Given-OCR` are Future Work prototypes excluded from primary evaluation.)*

---

### 1.3 Empirical Verification (`NEW_test`, from `CROSSVQA_RESULTS_TO_DATE.md`)

| Model | Mode | DocVQA ANLS | TextVQA Acc | Harmonic Mean (HM) | Transfer Gain (TG) | Forgetting Rate (FR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B6`** | `hard` | `63.55` | `52.90` | **`57.74`** | `-1.78` (`p=0.0072`) | `+4.14` (`p=0.0002`) |
| **`B6_soft`** | `soft` | `63.69` | `52.86` | **`57.77`** | `-1.82` (`p=0.0042`) | `+4.00` (`p=0.0002`) |
| **`Oracle(B2, B1)`** | ground-truth | `67.69` | `54.68` | **`60.49`** | `0.00` | `0.00` |
| **`M1_hard`** | `hard` | `63.47` | `56.30` | **`59.67`** | `+1.62` (`p=0.0208`) | `+4.22` (`p=0.0002`) |
| **`M1` (Proposed)** | `soft` | `66.50` | `56.43` | **`61.05`** | **`+1.75`** (`p=0.0108`) | **`+1.19`** (`p=0.0622`) |
| **`Oracle(B5, B4)`** | ground-truth | `71.36` | `58.96` | **`64.57`** | `+4.28` (`p=0.0002`) | `-3.67` (`p=0.0002`) |

- **`B6 -> M1`:** `+2.95%` DocVQA (`p=0.0002`), `+3.53%` TextVQA (`p=0.0002`), `ΔHM = +3.31%` (`p=0.0005`).
- **`M1_hard -> M1`:** `+3.04%` DocVQA (`p=0.0002`), `+0.13%` TextVQA (`p=0.5245`), `ΔHM = +1.38%` (`p=0.0005`) — showing that soft routing specifically protects DocVQA on ambiguous samples.
- **`DEMO` Runtime:** `DEMO/core/engine.py` extracts `last_routing_outputs` (`applied_weights` and `gate_weights`) and returns `router_weights` (`mode`, `w_doc`, `w_scene`, `soft_w_doc`, `soft_w_scene`) to the Gradio UI and `POST /v1/predict`.

---

## Part 2: Measuring Significance of Transfer Gain (`TG`) and Catastrophic Forgetting (`FR`)

Implemented in `EVALUATION/ALT_THREE_SPLITS/evaluate_statistical_suite.py`.

### 2.1 Paired Per-Sample Definitions

Both `TG` and `FR` are evaluated on aligned `sample_id`s:

- **Transfer Gain (`TG`):** Compares target model against `B1` (SceneVQA specialist) on **TextVQA VQA-Accuracy**:
  $$\text{TG}(\text{model}) = \text{Acc}_{\text{TextVQA}}(\text{model}) - \text{Acc}_{\text{TextVQA}}(\text{B1})$$
  *(For Few-Shot `1%–25%`, `TG` is paired against `B1@pct` at the matching data percentage.)*
- **Forgetting Rate (`FR`):** Compares `B2` (DocVQA specialist) against target model on **DocVQA ANLS**:
  $$\text{FR}(\text{model}) = \text{ANLS}_{\text{DocVQA}}(\text{B2}) - \text{ANLS}_{\text{DocVQA}}(\text{model})$$

### 2.2 Cluster-Aware Grouping

Multiple questions share the same underlying document (`ucsf_document_id` in DocVQA) or scene image (`image_id` in TextVQA). Because answers within the same image/document are correlated, naive i.i.d. question-level tests would overstate significance.

Therefore, `manifest_lookup` maps each `sample_id` to its `group_key` (`ucsf_document_id` / `image_id`), and all primary p-values and 95% CIs operate at the **cluster level**.

### 2.3 Two-Sided Paired Cluster Sign-Flip Permutation Test (`paired_permutation_test`)

With default `--n_permutations 5000`:

1. Compute the paired difference for each aligned question $i \in \{1, \dots, N\}$:
   $$d_i = s_i^{(A)} - s_i^{(B)}, \qquad \bar{d}_{\text{obs}} = \frac{1}{N} \sum_{i=1}^{N} d_i$$
2. Aggregate differences within each cluster $c \in \{1, \dots, C\}$:
   $$D_c = \sum_{i \in c} d_i$$
3. Under $H_0: \mathbb{E}[d_i] = 0$, draw `5,000` random Rademacher sign vectors $\sigma^{(b)} \in \{-1, +1\}^C$—flipping the sign of **an entire cluster at once**—and compute the null mean:
   $$\bar{d}^{(b)} = \frac{1}{N} \sum_{c=1}^{C} \sigma_c^{(b)} D_c$$
4. Compute the two-sided p-value with `+1` smoothing:
   $$p = \frac{\#\{b : |\bar{d}^{(b)}| \ge |\bar{d}_{\text{obs}}|\} + 1}{5000 + 1}$$
   *(Thus the smallest attainable p-value with 5,000 permutations is $1 / 5001 \approx 0.0002$.)*

### 2.4 Cluster Bootstrap CIs, TOST Equivalence, Harmonic Mean (`boot_p`), and Canonical Caching

1. **Cluster Block Bootstrap CI (`cluster_bootstrap_ci`):**
   Given $C$ clusters where cluster $c$ has score sum $S_c = \sum_{i \in c} x_i$ and question count $n_c = |c|$, each bootstrap replicate $b \in \{1, \dots, B\}$ draws $C$ clusters uniformly with replacement ($c_1^{(b)}, \dots, c_C^{(b)}$) and computes the size-weighted mean:
   $$\bar{x}^{(b)} = \frac{\sum_{r=1}^{C} S_{c_r^{(b)}}}{\max\!\left(\sum_{r=1}^{C} n_{c_r^{(b)}},\; 1\right)}$$
   Taking the $2.5\%$ and $97.5\%$ quantiles across $\bar{x}^{(1)}, \dots, \bar{x}^{(B)}$ gives the $95\%$ Cluster CI (`B = 2,000` for single-model metrics/HM; `B = 5,000` in `paired_permutation_test` for `[delta_ci_low, delta_ci_high]`).

2. **TOST Equivalence Tests (`tost_p_020`, `tost_p_025`):**
   From the `5,000` paired cluster bootstrap differences $\Delta^{(b)} = \bar{d}^{(b)}$, Two One-Sided Tests (TOST) evaluate equivalence within margin $\delta \in \{0.020, 0.025\}$ ($\pm 2.0\%$ and $\pm 2.5\%$):
   $$p_{\text{TOST}}(\delta) = \max\!\Big(\mathbb{P}^*\!\big(\Delta^{(b)} \le -\delta\big),\; \mathbb{P}^*\!\big(\Delta^{(b)} \ge +\delta\big)\Big)$$

3. **Harmonic Mean (`ΔHM`) Null-Centered Cluster Bootstrap (`compute_harmonic_mean_bootstrap_and_pairs`):**
   In each draw $b \in \{1, \dots, 2000\}$, DocVQA clusters ($G = 602$) and TextVQA clusters ($G = 2{,}537$) are resampled independently to form $\bar{d}_{\text{doc}}^{(b)}$, $\bar{d}_{\text{text}}^{(b)}$, and:
   $$\text{HM}^{(b)} = \frac{2\,\bar{d}_{\text{doc}}^{(b)}\,\bar{d}_{\text{text}}^{(b)}}{\max\!\big(\bar{d}_{\text{doc}}^{(b)} + \bar{d}_{\text{text}}^{(b)},\; 10^{-8}\big)}, \qquad \Delta^{(b)} = \text{HM}_B^{(b)} - \text{HM}_A^{(b)}$$
   For the two-sided p-value (`boot_p`), bootstrap differences are **null-centered** around their empirical mean $\bar{\Delta}^* = \frac{1}{B}\sum_{b=1}^{B} \Delta^{(b)}$ so $p(A, B) = p(B, A)$ holds strictly:
   $$p_{\text{boot}} = \frac{\#\big\{b : |\Delta^{(b)} - \bar{\Delta}^*| \ge |\Delta_{\text{obs}}|\big\} + 1}{2000 + 1}$$
   *(Smallest attainable `boot_p` with $B = 2{,}000$ is $1 / 2001 \approx 0.0005$.)*

4. **Canonical Pair-Cached Seeding (`_canonical_pair_seed`):**
   Every unordered pair `(lo, hi)` is tested once using seed `CRC32(f"{domain}:{lo}:{hi}") ^ boot_seed`, guaranteeing bit-identical symmetric p-values ($p(A, B) = p(B, A)$) across `TG`/`FR` columns and `pairwise_significance_*.csv`.

### 2.5 Interpreting `p`-Values for Done Routed Models ($\alpha = 0.05$)

| Comparison / Metric | Observed Gap | `p`-Value (Test) | Statistical Interpretation |
| :--- | :---: | :---: | :--- |
| **`M1` `TG` vs. `B1`** (TextVQA) | `+1.75%` | `0.0108` (`cluster_p`) | **Significant** positive transfer over the TextVQA specialist. |
| **`M1` `FR` vs. `B2`** (DocVQA) | `+1.19%` | `0.0622` (`cluster_p`) | **Not significant** at $\alpha = 0.05$ (borderline; forgetting vs. `B2` is not statistically proven). |
| **`M1_hard` / `B6` / `B6_soft` `FR` vs. `B2`** | `+4.22%` / `+4.14%` / `+4.00%` | `0.0002` (`cluster_p`) | **Highly significant** catastrophic forgetting on DocVQA. |
| **`M1_hard` → `M1`** (DocVQA) | `+3.04%` | `0.0002` (`cluster_p`) | **Significant** DocVQA protection from soft routing over hard routing. |
| **`M1_hard` → `M1`** (TextVQA) | `+0.13%` | `0.5245` (`cluster_p`) | **Not significant** — soft vs. hard routing behaves indistinguishably on TextVQA. |
| **`M1_hard` → `M1`** (`ΔHM`) | `+1.38%` | `0.0005` (`boot_p`) | **Significant** overall HM improvement from soft routing. |
| **`B6` → `M1`** (`ΔHM`) | `+3.31%` | `0.0005` (`boot_p`) | **Significant** overall gain from `M1` warm-started joint training + soft routing. |
| **`Oracle(B2, B1)` → `M1`** (`ΔHM`) | `+0.56%` | `0.2449` (`boot_p`) | **Not significant** — `M1` statistically **matches** `Oracle(B2, B1)` on HM rather than proving overall superiority. |

*(Note: In `CROSSVQA_RESULTS_TO_DATE.md`, `M1` vs. `B2` on DocVQA shows `p = 0.0622` in the main `FR` column and `p = 0.0724` in the `Oracle_B2_B1 → M1` pairwise row; both reflect the same `-1.19%` difference with minor Monte Carlo variation between separate permutation seeds.)*
