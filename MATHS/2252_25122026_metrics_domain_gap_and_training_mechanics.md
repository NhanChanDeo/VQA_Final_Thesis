# CrossVQA Notes: Evaluation Metrics, Domain-Gap Probing & Training Mechanics

**Date:** 2026-12-25  
**Scope:** `SmolVLM-500M-Base`, `seed=42`, `ALT_THREE_SPLITS`, `ebs64_v2` (Completed Runs `Z0, B1–B6, B3_2ep, M1, Oracle`)  
**Code References:** `TRAIN/src/metrics.py`, `TRAIN/src/losses.py`, `TRAIN/src/dataset.py`, `TRAIN/src/collator.py`, `TRAIN/src/trainer.py`, `TRAIN/ALT_THREE_SPLITS/configs/crossvqa_M1_M3.yaml`, `CROSSVQA_RESULTS_TO_DATE.md`

---

## Part 1: Evaluation Metrics (`TRAIN/src/metrics.py`)

### 1.1 DocVQA ANLS (`compute_anls`)

For a prediction $\hat{y}$ and ground-truth reference list $\{g_1, \dots, g_K\}$, both strings are normalized by `_normalize_answer` (lowercased, stripped, internal whitespace collapsed to a single space) to $\tilde{y}$ and $\tilde{g}_k$. With Levenshtein edit distance $\text{Lev}(\tilde{y}, \tilde{g}_k)$ and threshold $\tau = 0.5$:

$$\text{NLD}(\tilde{y}, \tilde{g}_k) = \frac{\text{Lev}(\tilde{y}, \tilde{g}_k)}{\max(|\tilde{y}|,\; |\tilde{g}_k|)}$$

$$\text{ANLS}(\hat{y}, \{g_k\}) = \max_{k \in \{1,\dots,K\}} \begin{cases} 1, & \text{if } \tilde{y} = \tilde{g}_k = \varepsilon \\ 1 - \text{NLD}(\tilde{y}, \tilde{g}_k), & \text{if } \text{NLD}(\tilde{y}, \tilde{g}_k) < 0.5 \\ 0, & \text{otherwise} \end{cases}$$

Any normalized edit distance $\ge 0.5$ is snapped to `0.0` so noisy partial character overlaps do not receive spurious credit.

### 1.2 TextVQA 10-Way Leave-One-Out (LOO) Accuracy (`compute_vqa_accuracy`)

TextVQA predictions and the $M = 10$ annotator ground-truth answers $\{a_1, \dots, a_M\}$ are first normalized using `normalize_vqa_answer` (official `EvalAIAnswerProcessor` rules: newline/tab stripping, punctuation removal/spacing with comma-in-number protection, non-decimal period stripping, number-word mapping `"zero"–"ten" -> "0"–"10"`, article removal `{"a", "an", "the"}`, and English contraction expansion).

Let $\tilde{y} = \text{norm}(\hat{y})$ and $\tilde{a}_j = \text{norm}(a_j)$:

- **Standard Benchmark Evaluation ($M \ge 4$, `leave_one_out=True`):**
  $$\text{Acc}_{\text{LOO}}(\hat{y}, \{a_1,\dots,a_M\}) = \frac{1}{M} \sum_{i=1}^{M} \min\!\left(\frac{\#\{j \neq i : \tilde{a}_j = \tilde{y}\}}{3.0},\; 1.0\right)$$
- **Short Reference Fallback ($M \le 3$, e.g., Demo 1–3 reference inputs):**
  $$\text{Acc}(\hat{y}, \{a_1,\dots,a_M\}) = \min\!\left(\frac{\#\{j : \tilde{a}_j = \tilde{y}\}}{3.0},\; 1.0\right)$$

### 1.3 Cross-Domain Aggregate & Tradeoff Metrics

Given dataset-level DocVQA mean $\text{ANLS}_{\text{doc}}$ and TextVQA mean $\text{Acc}_{\text{text}}$:

- **Harmonic Mean (`HM`):**
  $$\text{HM} = \frac{2 \cdot \text{ANLS}_{\text{doc}} \cdot \text{Acc}_{\text{text}}}{\text{ANLS}_{\text{doc}} + \text{Acc}_{\text{text}}}$$
- **Transfer Gain (`TG`):** $\text{TG}(\text{model}) = \text{Acc}_{\text{text}}(\text{model}) - \text{Acc}_{\text{text}}(\text{B1})$
- **Forgetting Rate (`FR`):** $\text{FR}(\text{model}) = \text{ANLS}_{\text{doc}}(\text{B2}) - \text{ANLS}_{\text{doc}}(\text{model})$

---

## Part 2: Phase A8/A9 Latent Domain-Gap Probing (`TRAIN/src/losses.py`)

Evaluated on `SmolVLM-500M-Base` (`NEW_validation`, `n_doc = 794`, `n_scene = 794`, `longest_edge = 1536`) over pooled visual projector embeddings (`960-d`).

### 2.1 Proxy A-Distance (`compute_proxy_a_distance`)

Measures linear separability between DocVQA ($y=0$) and TextVQA ($y=1$) visual embeddings using 5-fold cross-validated `LogisticRegression(max_iter=1000, random_state=42)` with strict **per-fold** `StandardScaler` fitting:

$$d_A = \max\!\big(0.0,\; 2(1 - 2\epsilon)\big)$$

where $\epsilon$ is the mean validation classification error rate across the 5 folds ($d_A \to 2$ indicates near-perfect domain separability; $d_A \to 0$ indicates domain invariance).

- **Standard `StratifiedKFold`:** Accuracy $= 99.56\%$, $\epsilon = 0.004408$, $d_A = 1.982366$.
- **Parent-Document `StratifiedGroupKFold` (`d_{A,\text{grp}}`):** Groups DocVQA by `ucsf_document_id` ($G = 421$) and TextVQA by `image_id` ($G = 794$) so zero parent documents/images span train and validation folds: Accuracy $= 99.50\%$, $\epsilon = 0.005038$, $d_{A,\text{grp}} = 1.979849$.

### 2.2 Implemented Phase A9 RKHS MK-MMD (`compute_rkhs_mmd` / `_mmd_from_tensors`)

> **Implementation vs. Design Note:** [0716_22112026_MMD_vs_InfoNCE_alignment_loss.md](file:///c:/Users/tungb/OneDrive%20-%20ptit.edu.vn/PTIT_BuuChinhVienThong/SOTSUGYOU%20pending/MATHS/0716_22112026_MMD_vs_InfoNCE_alignment_loss.md) describes an unbiased diagonal-excluded MK-MMD with a dynamic median heuristic. The actual Phase A9 evaluation code in `TRAIN/src/losses.py` computes the following $L_2$-normalized fixed-bandwidth estimator instead:

1. **Row-wise $L_2$ Normalization:** $\hat{x}_i = x_i / \|x_i\|_2$, $\hat{y}_j = y_j / \|y_j\|_2$.
2. **Fixed Multi-Scale RBF Kernel Sum** with $\sigma \in \{0.5, 1.0, 2.0, 4.0, 8.0\}$:
   $$K_{\text{multi}}(u, v) = \sum_{\sigma \in \{0.5, 1, 2, 4, 8\}} \exp\!\left(-\frac{\|u - v\|_2^2}{2\sigma^2}\right)$$
3. **Full-Mean Clamped Estimator:**
   $$\widehat{\text{MMD}}^2(X, Y) = \max\!\left(0,\; \frac{1}{n_x^2}\sum_{i, i'} K_{\text{multi}}(\hat{x}_i, \hat{x}_{i'}) + \frac{1}{n_y^2}\sum_{j, j'} K_{\text{multi}}(\hat{y}_j, \hat{y}_{j'}) - \frac{2}{n_x n_y}\sum_{i, j} K_{\text{multi}}(\hat{x}_i, \hat{y}_j)\right)$$
   On `SmolVLM-500M-Base` (`NEW_validation`), this produces $\widehat{\text{MMD}}^2 = 0.917291$.

---

## Part 3: Data Scheduling, Masking & Optimization Mechanics

### 3.1 Mega-Batch Resolution Bucketing (`TRAIN/src/dataset.py`)

In `mega_batch_bucket_indices(indices, areas, batch_size, seed, mega_batch_mult=32)`:

1. Full micro-batches (`head = indices[:(N // B) * B]`) are partitioned into mega-batches of size $M = 32 \cdot B$ (while any trailing partial batch `tail` stays at the end so mid-epoch resume offsets remain exact multiples of $B$).
2. Within each mega-batch, samples are sorted descending by image pixel area $A_i = W_i \times H_i$ (read lazily from metadata/headers without full pixel decode).
3. Each mega-batch is sliced into contiguous micro-batches of size $B$, and the list of micro-batches is shuffled deterministically by epoch seed—preserving stochasticity while minimizing visual tile padding waste.

### 3.2 Anchor-Interleaved Replay (`AnchorInterleavedDomainDataset`)

For `M1` Stage 2 (`doc_anchor_ratio = 0.25` in `crossvqa_M1_M3.yaml`), `AnchorInterleavedDomainDataset` emits 1 DocVQA anchor sample every `period = scene_per_doc + 1` steps alongside `scene_per_doc` TextVQA samples, cycling the DocVQA stream deterministically with seed `seed + epoch * 1009 + doc_cycle * 37` until the TextVQA epoch completes.

### 3.3 Answer-Only Causal LM Masking & Sample Weighting (`TRAIN/src/collator.py` & `trainer.py`)

1. **Label Masking (`CrossVQADataCollator`):**
   Training sequences concatenate `[formatted_prompt] [target_answer][eos_token]`. Labels set `labels[attention_mask == 0] = -100` (so `eos_token` is retained even when `pad_token_id == eos_token_id`) and mask `labels[i, :prompt_len_i] = -100` so loss is computed **only** on answer tokens + EOS.
2. **Weighted Causal LM Loss (`_compute_weighted_causal_lm_loss`):**
   When `sample_weights` are active (otherwise standard Hugging Face `outputs.loss`), token cross-entropy $\ell_{i,t}$ is averaged over valid answer tokens per sample and weighted across the batch:
   $$\mathcal{L}_{\text{VQA}} = \frac{1}{B} \sum_{i=1}^{B} \omega_i \cdot \frac{\sum_{t} \mathbb{I}[y_{i,t} \neq -100]\,\ell_{i,t}}{\max\!\big(\sum_{t} \mathbb{I}[y_{i,t} \neq -100],\; 1\big)}$$
   where `_compute_soft_weight` assigns $\omega_i = 1.0$ for DocVQA and $\omega_i = \min(1.0,\; \max(0.33,\; \text{match\_count}_i / 3.0))$ for TextVQA consensus weighting.

### 3.4 Optimization & Cosine LR Schedule (`TRAIN/src/trainer.py`)

With `effective_batch_size = 64` (e.g., `per_device_train_batch_size = 16`, `gradient_accumulation_steps = 4`), `lr = 4e-4`, `weight_decay = 0.01`, `max_grad_norm = 1.0`, and `warmup_ratio = 0.05`:
- Total optimizer steps: $T = \max\!\big(1,\; \lceil (\text{batches\_per\_epoch} \cdot \text{epochs}) / \text{grad\_accum}\rceil\big)$
- Linear warmup for $T_w = \lfloor 0.05 \cdot T \rfloor$ steps, followed by cosine decay (`get_cosine_schedule_with_warmup`) to $0$ at step $T$.
