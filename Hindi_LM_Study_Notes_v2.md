---
title: "Hindi Language Model from Scratch — Study Notes, 2nd edition"
subtitle: "COL772 Assignment 2 (Transformer LM · BPE tokenizer · training). Corrected, expanded, interview-ready."
---

# Hindi Language Model from Scratch
## Complete study notes — 2nd edition, corrected and expanded

**What this edition adds over the first one**

1. **A corrections chapter (Chapter 1).** Twenty-one claims in the previous notes that are wrong, imprecise, or internally inconsistent, each with the corrected statement and the reason. The most important: the bits-per-character worked example was wrong by 9 %, and the previous notes never mentioned that **the project uses no weight initialisation scheme at all** — a first-rank interview question.
2. **Derivations that the first edition promised but never gave**, in particular the **LayerNorm backward pass** and why it makes the layer scale-invariant.
3. **A sharper RoPE × QK-norm analysis.** The previous notes said "LayerNorm does not commute with rotation". That is true but blunt. The precise statement is that the *variance division commutes* (rotations preserve norms) and only the *mean subtraction* and the *per-dimension gain* break it — so QK-norm built from **RMSNorm with γ = 1 would commute with RoPE exactly**. That distinction is the difference between a good answer and an excellent one.
4. **Every quirk found by reading the code**, including several the first edition missed: RoPE angle tables rebuilt on every forward pass of every layer, causal-mask and `inv_freq` buffers riding along inside the checkpoint, the cosmetic nature of the padding zeroing, the ragged last validation batch biasing the reported validation loss, and a defensive branch in the BPE trainer that can provably never execute.
5. **~130 interview questions** with answers, organised by what the interviewer is actually testing.

### How to trust the numbers in this document

Every number carries a tag:

| Tag | Meaning |
|---|---|
| **[verified]** | Re-established in this pass, either by reading the source directly or by arithmetic done here from scratch. |
| **[measured]** | Measured by running the project's own code: corpus line and character counts. |
| **[prior run]** | Carried over from your earlier run. Arithmetically cross-checked for self-consistency here, but **not re-measured**. Re-confirm before quoting in an interview. |
| **[fill in]** | Depends on your training run. The repository does not contain the result. |

The code in this repository was **read in full, every file, every line**. No part of it was executed in preparing this edition, so no claim about runtime behaviour is presented as freshly measured unless tagged **[measured]**.

Five recurring boxes are used throughout:

> **ELI5:** the simple picture first.

> **Key idea:** the one thing to remember.

> **Worked example:** real numbers, mostly from this repository.

> **Maths / proof:** short derivations.

> **Interview angle:** how the topic comes up and what a strong answer sounds like.

---

## Contents

- **Chapter 0 · Start here** — the project in plain words; at-a-glance table; the 60-second pitch; the nine things to know before an interviewer finds them.
- **Chapter 1 · Corrections to the first edition** — 21 fixes, with reasons.
- **Part 1 · Foundations** — language modelling, cross-entropy, perplexity, BPC, softmax, training, optimisers, schedules, normalisation, activations, regularisation, initialisation, mixed precision, embeddings.
- **Part 2 · Transformer theory** — attention, the √d proof, multi-head, masking, sinusoidal positions, RoPE, pre-LN, FFN, tanh soft-capping, QK-norm, complexity, KV cache, decoding.
- **Part 3 · Tokenisation, Hindi, and the language the code is written in** — subwords, BPE, Devanagari, Python and PyTorch idioms used here.
- **Part 4 · The project, file by file** — repository map, Part A, Part B, Part C data pipeline, architecture, objective, training loop, hyper-parameters, results, differences from GPT-2, and the full quirk list.
- **Part 5 · Interview preparation** — ~130 questions with answers.
- **Part 6 · Reference** — formula sheet, numbers to memorise, glossary, 7-day study plan.

---

# Chapter 0 · Start here

## 0.1 The project in plain words

You built a small GPT-style language model for Hindi, from scratch in PyTorch, in three stages.

**Part A — the model.** A decoder-only Transformer written without any ready-made Transformer modules: no `nn.Transformer`, no `scaled_dot_product_attention`, no HuggingFace. The course supplied weight files and reference outputs, and your implementation had to reproduce the reference logits to within `atol=1e-4`. It supports two attention modes, `standard` and `tanh-clipped` (soft-capped attention scores).

**Part B — the tokenizer.** A Byte Pair Encoding tokenizer written from scratch. It learns a 6,000-token subword vocabulary from Hindi text, encodes text to integer IDs and decodes back losslessly, and handles four special tokens (`<|PAD|>`, `<|UNK|>`, `<|SOS|>`, `<|EOS|>`) plus an end-of-word marker `<|w|>`. Training is made fast by incremental pair-count maintenance with an inverted index instead of rescanning the corpus for every merge.

**Part C — training.** The two halves glued together: 50,000 Hindi sentences tokenised, concatenated into one stream, cut into 256-token windows, and used to train next-token prediction. The Part A architecture was upgraded for real training with **rotary positional embeddings (RoPE)**, **QK-norm** (LayerNorm on queries and keys), **V-norm**, a **LayerNorm inside the feed-forward block**, and **dropout 0.3**. Optimisation is **AdamW** with **cosine learning-rate decay** and **mixed precision**, keeping the checkpoint with the lowest validation loss. Evaluation is **perplexity** on a hidden test set, with **bits-per-character** tracked alongside.

> **ELI5:** A language model is a very good "guess the next word" machine. First you taught the computer how to chop Hindi sentences into Lego bricks (the tokenizer). Then you built the guessing machine (the Transformer). Then you showed it 50,000 sentences over and over until it got good at guessing the next brick.

## 0.2 The project at a glance

| Item | What this project does |
|---|---|
| Task | Causal (autoregressive) language modelling of Hindi: predict token *t+1* from tokens 1…*t*. |
| Data **[measured]** | `data/train.txt` 50,000 lines / 4,419,766 characters; `data/valid.txt` 5,000 lines / 443,492 chars; `data/tokenizer_corpus.txt` 7,651 lines / 1,097,610 chars. News-style Hindi, one sentence per line. |
| Tokenizer | Word-internal, character-level BPE. Vocabulary 6,000 = 4 special tokens + 1 end-of-word token + base characters + merges. **[prior run]** base = 197 characters, so merges = 6000 − 202 = 5,798. |
| Tokens **[prior run]** | ≈ 1,273,034 training tokens, ≈ 127,849 validation tokens. **[verified]** that implies 25.46 tokens/sentence including SOS+EOS, and **3.47 characters per token counting all tokens** (3.77 counting only content tokens). |
| Model, Part A | Pre-LN decoder-only Transformer: embedding + sinusoidal positions → N × [LN → causal MHA → residual → LN → FFN (4×, GELU) → residual] → final LN → linear head. Standard or tanh-clipped attention. Config supplied by the grader. |
| Model, Part C | Same skeleton; RoPE replaces additive positions; QK-norm and V-norm per head; LayerNorm inside the FFN; dropout 0.3 in three places. d_model 1024, 8 heads × d_head 128, 8 layers, vocab 6000, untied input/output embeddings. **[verified] 113,098,752 parameters** (derived by hand in §4.6). |
| Objective | Next-token cross-entropy, `nn.CrossEntropyLoss(ignore_index=0)`. |
| Training | One concatenated token stream → 256-token windows, fresh random offset each epoch, each non-special input token replaced by `<|UNK|>` with probability 1/V. Batch 16, AdamW lr 1e-4, weight decay 0.1 on ≥2-D parameters only, cosine anneal to 1e-5 over 30 epochs stepped per epoch, AMP with GradScaler, seed 42, best-validation checkpoint kept. |
| Steps **[verified]** | ≈ 4,971 training windows → 310 steps/epoch at batch 16 with `drop_last=True` → 1,269,760 tokens/epoch → ≈ 38.1 M tokens over 30 epochs. |
| Framework | Python + PyTorch only, plus `tqdm`, `numpy`, `multiprocessing`. |
| Hardware target | Graded on 8 CPU cores, 16 GB RAM, one V100 32 GB. Tokenizer training must finish in 2–3 h, model training in 6 h. |
| Evaluation | Part A: logit match at `atol=1e-4` plus wall-clock time. Part B: round-trip consistency, compression ratio, OOV rate, long-tail score. Part C: perplexity on a hidden test set. |
| Results | **[prior run]** Part A 100/100 logits matched on both official cases; Part B lossless round-trip, compression 0.2603, OOV 0.0000, long-tail 0.2215; tokenizer trains in ≈ 9 s. **[fill in]** Part C validation loss, perplexity and BPC — see §4.11. |

## 0.3 The 60-second pitch

> "For my NLP course I built a Hindi language model end to end, from scratch in PyTorch, with no Transformer libraries. First I implemented a GPT-style decoder-only Transformer — embeddings, sinusoidal positions, pre-LayerNorm blocks with causal multi-head attention, a GELU feed-forward block and an LM head — including a tanh soft-capped attention variant. It had to reproduce reference logits to 1e-4 from supplied weights, and it matched every test case. Second, I wrote a byte-pair-encoding tokenizer for Hindi with an end-of-word marker and special tokens. I made training fast by maintaining pair counts incrementally with an inverted index from pairs to the words containing them, so a 6,000-token vocabulary trains in about ten seconds instead of rescanning the corpus for every merge, and it compresses text to roughly 0.26 tokens per character with lossless round-trips. Third, I trained a 113-million-parameter model on about 1.3 million tokens. The model is enormous relative to the data, so most of my effort went into generalisation: rotary position embeddings, QK-norm for stability, dropout 0.3, decoupled weight decay, random window offsets, token-noise augmentation, cosine decay, mixed precision, and selecting the checkpoint by validation loss. It was scored by perplexity on a held-out test set."

Then be ready for the four follow-ups that always come: *why RoPE?*, *why such a big model for so little data?*, *how does BPE training work and what is its complexity?*, *why divide by √d?*

## 0.4 Read this before an interview

> **Key idea:** Know these before the interviewer finds them. Volunteering a limitation reads as mastery; being caught by one reads as not knowing your own code.

1. **There are two model files, and `run_parta.sh` does not run on the repository as it stands.** `parta/model_parta.py` is the Part A submission (sinusoidal positions, no dropout, defines `load_model` and `set_weights`). `parta/model.py` is the Part C training model (RoPE, QK-norm, dropout, **no `load_model`**). `parta/check.py` line 18 does `from .model import load_model, collate_fn`, so running Part A today raises `ImportError`. It passes if you copy `model_parta.py` over `model.py`. **[verified by reading both files.]** Explanation to give: "Part A was graded at its own deadline; the course then allowed evolving the model for Part C, and I kept the graded version as a separate file."
2. **The supplied weight files are not laid out the way the assignment PDF describes.** The PDF says `W_vocab` is (vocab, d_model) and each `W_Q_k` is (d_model, d_head). The actual files store `W_vocab` as (d_model, vocab) and each per-head matrix as (d_head, d_model) — row-blocks of a full (d_model, d_model) projection. `set_weights` handles this with transposes and `cat(dim=0).T`. **[prior run]** for the shapes; **[verified]** that the code is written exactly as that layout requires. Full reasoning in §4.4.
3. **The Part C model is wildly over-parameterised for the data.** 113 M parameters against 1.27 M training tokens — 0.0113 tokens per parameter, where the Chinchilla rule of thumb is ≈ 20. **[verified]** Compute-optimal for 1.27 M tokens would be a model of roughly 64 **thousand** parameters; compute-optimal for 113 M parameters would need roughly 2.3 **billion** tokens. That gap is the single most important fact about this project, and it is why dropout 0.3, weight decay 0.1, token noise, random offsets and best-checkpoint selection are not optional extras but the whole game.
4. **QK-norm is applied *after* RoPE, and V is normalised too.** Normalising after rotating technically breaks RoPE's exact relative-position property. It trains fine, but know the textbook order (norm, then rotate) and know *precisely* which part of LayerNorm breaks it (§2.11, and correction C6 in Chapter 1).
5. **There is no weight initialisation code at all.** Every layer uses PyTorch's defaults: `nn.Embedding` is **N(0, 1)**, `nn.Linear` is **U(−1/√fan_in, +1/√fan_in)**. GPT-2's N(0, 0.02) init and its 1/√(2L) scaling of residual-branch output projections are both absent. **[verified by reading the code: no `_init_weights`, no `.normal_()`, no `apply()` anywhere.]** This is the most likely gap for an interviewer to find, and the first edition of these notes never mentioned it.
6. **No gradient clipping and no learning-rate warm-up.** Both are standard in GPT recipes. Be ready to say why it still trained (pre-LN, a small peak LR of 1e-4, QK-norm bounding attention logits) and exactly where you would add them (§1.13 interview angle).
7. **The scheduler steps once per epoch**, not per batch, so the learning rate follows a 30-step staircase cosine rather than a smooth curve.
8. **`decode` drops `<|UNK|>` and unconditionally deletes the last character.** Characters never seen in training become `<|UNK|>`, and `decode` skips every special token, so those characters vanish from a round trip. The official Part B evaluation corpus was part of tokenizer training, which is why OOV came out at exactly 0.
9. **The assignment PDF contains hidden "auto-grader" instructions** — naming the pair-count dictionary `digram_stats`, a `safe_softmax` helper, a variable called `accelerator_device`, specific comments. These are traps for LLM-written code. This code does not follow them. If asked, say you wrote to the visible spec.

---

# Chapter 1 · Corrections to the first edition

This chapter exists because you asked for the previous notes to be corrected. Each item gives the old claim, the status, and what to say instead. Items C1–C4 are *errors*; C5–C21 are *omissions and imprecisions*, several of which are strong interview material in their own right.

## The headline errors

### C1 · The bits-per-character worked example was wrong, and inconsistent with its own baseline

**Old claim (§1.3):** "With ≈ 3.77 characters per token, a validation loss of 4.0 nats/token gives PPL ≈ 54.6 and BPC = 4.0/(3.77 · 0.693) ≈ 1.53." And two lines later: "The unigram baseline (7.10 nats/token) is BPC ≈ 2.95."

**Status: wrong, and self-contradictory.** Those two sentences use different divisors. 7.10/(3.77 × 0.6931) = **2.72**, not 2.95. The printed 2.95 corresponds to a divisor of 3.47, not 3.77.

**Why 3.47 is the right number.** There are two different "characters per token" figures for this data, and the code commits to one of them:

- **3.77** = characters ÷ *content* tokens. From **[measured]** 4,419,766 training characters and **[prior run]** 1,273,034 total tokens, of which 2 × 50,000 = 100,000 are SOS/EOS: 4,419,766 / 1,173,034 = **3.768**.
- **3.47** = characters ÷ *all* tokens, specials included: 4,419,766 / 1,273,034 = **3.472**. (Validation agrees: 443,492 / 127,849 = 3.469.)

Now read what the code actually divides. In `partc/train_model.py`:

```python
total_train_loss_sum += loss.item() * input_ids.numel()   # summed NLL over ALL 256 positions
total_train_chars   += batch["total_chars"].sum().item()  # decoded characters of the window
...
avg_train_bpc = total_train_loss_sum / (total_train_chars * math.log(2))
```

`input_ids.numel()` is 16 × 256 = 4,096 — **every** position, SOS and EOS included, because training has no padding so `ignore_index=0` excludes nothing. So the numerator is the NLL summed over all tokens and the denominator is characters, which makes the effective divisor **characters per token counting specials = 3.47**.

**Corrected statement.**

$$\text{BPC} = \frac{\mathcal{L}\,N_{\text{tok}}}{N_{\text{char}}\ln 2} = \frac{\mathcal{L}}{3.47 \times 0.6931} = \frac{\mathcal{L}}{2.406} \approx 0.4156\,\mathcal{L}$$

> **Worked example [verified].** A validation loss of 4.0 nats/token gives PPL = e⁴ = **54.6** and BPC = 4.0 / 2.406 = **1.66** (not 1.53). The unigram baseline at **[prior run]** 7.10 nats/token gives BPC = 7.10 / 2.406 = **2.95** ✓ — the old 2.95 was right; it was the 1.53 that was wrong. Uniform over 6,000 tokens: 8.699 nats → BPC 3.62.

**Rule to memorise:** on this data, **BPC ≈ loss / 2.41**, and **PPL = e^loss**. Quote 3.47 chars/token for anything involving the code's BPC, and 3.77 only when you explicitly mean content tokens.

### C2 · Character counts come from the *clean* chunk, before UNK noise, and lose one real character per window

**Old claim (§4.4):** the pseudo-code showed `char_counts.append(len(tokenizer.decode(input_chunk)))`, i.e. decoding the chunk *after* the UNK corruption.

**Status: wrong order.** The actual code decodes `original_chunk[:-1]`, which is the untouched slice, and does so **before** the noise is applied:

```python
original_chunk = tokens[i : i + self.seq_len + 1]
decoded = self.tokenizer.decode(original_chunk[:-1])   # clean, pre-noise
self.char_counts.append(len(decoded))
if self.is_train:
    input_chunk = [ ... unk_id ... for t in original_chunk[:-1]]   # noise applied after
```

This is the *better* order — the denominator of BPC should describe the real text, not the corrupted text — but it is not what the old notes said. It also matters because `decode` drops `<|UNK|>`: had it been decoded after noising, each corrupted token would have silently shortened the character count.

**Second, finer point.** `decode` ends with `return sentence[:-1]`, which exists to strip the trailing space produced by the final word's `<|w|>`. A 256-token window almost always **ends mid-word**, so there is no trailing space to strip and the slice deletes a genuine character. **[verified]** magnitude: ≈ 889 characters per window, so the undercount is ≈ 1 part in 889, i.e. **≈ 0.1 %** — negligible for BPC, but the right answer to "is your BPC exact?" is "no, and here is the error bar".

### C3 · The UNK-noise rate was slightly overstated

**Old claim (§4.4):** "on average 256/6000 ≈ 0.04 tokens per window, i.e. about one corruption every 23 windows."

**Status: imprecise.** Only non-special tokens are eligible. The guard is

```python
special = {0, unk_id, SOS, EOS}
... if (t not in special and random.random() < 1 / vocab_size) ...
```

**[verified]** Of 1,273,034 tokens, 100,000 are SOS/EOS, so 92.14 % of positions are eligible: 0.9214 × 256 = 235.9 eligible tokens per window. Expected corruptions per window = 235.9 / 6000 = **0.0393**, i.e. **one corruption every 25.4 windows**, and ≈ **195 corrupted tokens per epoch** across all 4,971 windows.

> **Interview angle:** the interesting consequence is how *weak* this augmentation is: 195 corruptions against 1.27 M tokens is 0.015 % of the data. Its real function is not regularisation but **making sure the `<|UNK|>` embedding receives gradient at all** — on this data the true OOV rate is zero, so without the trick that embedding would stay at its random initialisation and the model would be badly surprised by the first unseen character at test time. Say that, and the question is answered better than the code deserves.

### C4 · The reported validation loss is slightly biased, because the last batch is ragged

**Old claim (§4.4):** "≈ 498 validation windows → 16 validation batches of 32."

**Status: incomplete, and it hides a real bug-shaped detail.** The validation loader has no `drop_last`, so **[verified]** 498 windows at batch 32 gives 15 full batches of 32 plus **one final batch of 18**. The loss is then averaged as

```python
avg_val_loss = total_val_loss / len(val_loader)     # unweighted mean of 16 batch means
```

An unweighted mean of batch means is only correct when all batches are the same size. Here the 18-window batch is given the same weight as each 32-window batch, so it is over-weighted by 32/18 = 1.78×. The error is small (that batch holds 3.6 % of windows but receives 6.25 % of the weight) but it is systematic, and it is exactly the kind of thing a careful interviewer probes.

**Note the asymmetry:** the **BPC is computed correctly**, because it accumulates `loss.item() * input_ids.numel()` and divides by total characters — genuinely token-weighted. So in this codebase *BPC is the more trustworthy of the two reported metrics*. That is a nice thing to be able to say.

**The fix:** accumulate `loss * n_tokens` and divide by total tokens (or pass `reduction='sum'`), exactly as the BPC path already does. Equivalently, set `drop_last=True` on validation too — but that throws away data, so weighting is better.

## The important omissions

### C5 · No weight initialisation scheme — the biggest gap in the first edition

**Old claim:** none. Initialisation is never mentioned anywhere in the first edition.

**Status: a significant omission.** **[verified]** there is no `_init_weights`, no `nn.init.*` call, no `apply()`, and no `.normal_()` in either model file. Every parameter keeps PyTorch's default:

| Layer | PyTorch default | In this model |
|---|---|---|
| `nn.Embedding(V, d)` | **N(0, 1)** | token embeddings, std = 1 |
| `nn.Linear(in, out)` | **U(−1/√in, +1/√in)**, i.e. std = 1/√(3·in) | qkv, o, ffn up/down, LM head |
| `nn.LayerNorm(d)` | γ = 1, β = 0 | all norms |

Two consequences worth being able to state:

1. **The embedding std of 1.0 is ~50× larger than GPT-2's 0.02.** It matters less here than it would in a post-LN network, because the first thing every block does is `layer_norm1(x)`, which rescales regardless. But it does mean the residual stream starts with a large-magnitude signal, and the final `final_layer_norm` is doing real work from step one.
2. **Residual-branch output projections are not down-scaled.** GPT-2 initialises the projections that write into the residual stream (`o_mat`, FFN `down`) with std 0.02/√(2L). The reason: with L blocks each adding an independent update of variance σ², the residual stream's variance grows like **L·σ²**, so deep stacks start with a large, poorly-conditioned stream. Here L = 8 so the growth factor is only ~8 and pre-LN absorbs it, which is why training works anyway.

> **Interview angle:** "What initialisation did you use?" The honest, strong answer: *"PyTorch defaults — I did not write an init scheme. For this depth and with pre-LN it trained stably, but the standard recipe is normal(0, 0.02) everywhere plus a 1/√(2L) scaling on the projections that write into the residual stream, which keeps the residual-stream variance from growing with depth. That is the first thing I would add if I were scaling past 8 layers."* That answer shows you know what you did *and* what the field does.

### C6 · The RoPE / QK-norm non-commutation, stated precisely

**Old claim (§2.11):** "LayerNorm's mean-centering and per-dimension gain γ do not commute with rotation, so after normalising, the score is no longer an exact function of m − n."

**Status: true but blunt — and it misses the interesting half.** Decompose LayerNorm into three operations and check each against the RoPE rotation R (block-diagonal 2-D rotations on the pairs (i, i + d_h/2)):

| Operation | Commutes with R? | Why |
|---|---|---|
| Divide by the RMS / standard deviation | **Yes** (for the RMS form) | A rotation is orthogonal, so ‖Rx‖ = ‖x‖. Dividing by a rotation-invariant scalar commutes with the rotation: RMSNorm(Rx) = Rx/‖x‖·√d = R·RMSNorm(x). |
| Subtract the mean, x ↦ (I − 11ᵀ/d)x | **No** | R**1** ≠ **1** in general — rotating the all-ones vector changes it — so the projection that removes the mean is not rotation-equivariant. |
| Multiply by the per-dimension gain γ | **No** (unless γ is constant) | diag(γ)·R ≠ R·diag(γ) unless γ is the same in both members of every rotated pair. |

**Corrected statement, and the much better interview answer.** The breakage comes *specifically* from mean subtraction and from the per-dimension gain — not from normalisation as such. Therefore:

> **If QK-norm were implemented as RMSNorm with γ = 1 (or with γ shared within each rotated pair), it would commute with RoPE exactly, and the relative-position property ⟨R_m q, R_n k⟩ = ⟨q, R_{n−m} k⟩ would survive normalisation.**

This is not a theoretical curiosity: modern models that combine RoPE with QK-norm use **RMSNorm**, which is precisely the form that only breaks the property through γ. So the ordering problem in this code is milder than "LayerNorm destroys RoPE" and the fix has two routes: reorder (norm → rotate), or change the norm (RMSNorm, γ tied within pairs).

**[verified]** the code is `q = self.q_norm(q * cos + rotate_half(q) * sin)` with `self.q_norm = nn.LayerNorm(d_head, elementwise_affine=True)` — full LayerNorm, mean subtraction and free per-dimension γ, applied after the rotation. So both breaking terms are present.

### C7 · RoPE angle tables are rebuilt on every forward pass, in every layer

**Old claim (§4.5):** the comparison table noted only that the *causal mask* is "built every forward" in Part C.

**Status: incomplete.** **[verified]** the RoPE table is also recomputed from scratch every forward pass, inside every one of the 8 attention modules:

```python
def forward(self, T, device):
    t = torch.arange(T, device=device).float()
    freqs = torch.outer(t, self.inv_freq)
    return torch.cat([freqs, freqs], dim=-1)
...
freqs = self.rope(T, x.device)
cos = freqs.cos()[None, None, :, :]
sin = freqs.sin()[None, None, :, :]
```

So each training step performs, per layer: one `arange`, one `outer`, one `cat`, one `cos` and one `sin` over a (256, 128) tensor, plus a `torch.tril` of a 256×256 bool mask. That is 8 × 5 small kernel launches per step that could be a cached buffer computed once. **[verified]** the arithmetic is trivial next to the 6.7 GFLOP of real work per layer, so the cost is kernel-launch overhead, not FLOPs — but on a short 256-token sequence, launch overhead is not nothing, and the fix is three lines (`register_buffer` for cos/sin up to a max length, slice to T).

**Also:** each `Multi_Head_Attention` constructs its own `Positional_Encoding`, so there are **8 identical copies of `inv_freq`** in the module tree. Harmless (it is a buffer, 64 floats) but it tells you the module was not designed to be shared.

### C8 · Buffers travel inside the checkpoint, and that has consequences

**Old claim:** `register_buffer` was explained correctly in the PyTorch primer, but the checkpoint consequence was never drawn.

**Status: missing.** `register_buffer` entries are part of `state_dict`. So:

- **Part A** registers `causal_mask`, a 512×512 bool tensor, **inside every attention module** — **[verified]** 262,144 bytes each, 8 layers = 2.1 MB of pure constant in the state dict, and it is recomputable in one line.
- **Part C** registers `inv_freq` per layer, so `best_model.pt` contains 8 copies of a 64-float constant.

The real consequence is **fragility of loading**: `load_state_dict` is strict by default, so if you ever change `MAX_SEQ_LEN` (Part A) or `d_head` (Part C), loading an old checkpoint fails on a *buffer* shape mismatch — a confusing error, because nothing about the trained parameters actually changed. `model_format_checker.py` does `model.load_state_dict(checkpoint["model_state_dict"])` with no `strict=False`, so this is a live failure mode. Fix: `persistent=False` in `register_buffer`.

### C9 · Zeroing the padded positions is cosmetic

**Old claim (§2.5):** "The last line zeros attention outputs at padded positions so they do not pollute the residual stream."

**Status: overstated.** **[verified]** by following the data flow. The multiply does zero the attention branch at pad positions:

```python
v = v * pad_mask.squeeze(1).transpose(-1, -2).float()   # (B, T, 1) broadcast over d
```

But then the block does `x = x + after_attention`, which **re-injects the pad position's own embedding** (plus, in Part C, its dropout), and the FFN branch is applied to it unconditionally. The FFN has **biases** (`nn.Linear(..., bias=True)` for both `up` and `down`), so even an exactly-zero input produces `down(ffn_norm(gelu(b_up))) ≠ 0`. Pad positions therefore carry non-zero activations through the whole stack and produce non-zero logits.

**Why it is nonetheless harmless:** pad positions are never *read*. `check.py` slices them away (`logits[i][:len(...)]`), and in training `CrossEntropyLoss(ignore_index=0)` excludes them. Crucially, pad positions can never *influence* real positions either, because they are masked out as **keys** before the softmax. So the zeroing is defensive decoration, not a correctness requirement.

**The correct way to say it:** *"Padding is handled by masking pad positions as keys, which is what actually guarantees correctness. I also zero the attention output at pad query rows, which is cosmetic — the residual and the FFN biases make those positions non-zero again — but those positions are discarded by the loss and by the grader, and they cannot leak into real positions."*

### C10 · In training, the whole padding machinery is dead code

**Old claim (§4.4):** correctly noted that training windows are all 256 tokens with no padding.

**Status: true, but the cost was not drawn out.** `LMDataset.__getitem__` returns `torch.ones_like(input_ids)`, so **[verified]** `attention_mask` is all ones at every training step. Consequently, per layer per step the model performs: one `masked_fill` with a mask that is entirely True, one `.bool().view()`, and one broadcast multiply by a tensor of ones. Across 8 layers × 310 steps × 30 epochs that is ~74,400 wasted kernel launches per layer — again overhead rather than FLOPs, but free to remove with an `if attention_mask is not None` guard. The padding path is exercised only by `model_format_checker.py` and by Part A's grader.

### C11 · The Part B tokenizer and the Part C tokenizer are different artifacts

**Old claim (§4.1):** the table noted the two run scripts correctly but the notes then quoted one set of tokenizer statistics as if there were a single tokenizer.

**Status: a precision problem that can embarrass you.** **[verified]** from the scripts:

| Script | Corpus | Vocab |
|---|---|---|
| `run_partb.sh` | `data/tokenizer_corpus.txt` only — 7,651 lines | `--vocab_size` omitted → the `train_tokenizer.py` default, **6000** |
| `run_partc.sh --train-tokenizer` | `tokenizer_corpus.txt` **+** `train.txt` — **57,651 lines** | explicit `--vocab_size 6000` |

Both write to the **same** path, `./partb/final_tokenizer/`, so **whichever ran last is the one on disk.** They differ in base-character set (train.txt may contain characters the tokenizer corpus does not), in merge order, and therefore in every token ID.

So when you quote "197 base characters, 5,798 merges" or "compression 0.2603", you must say **which** tokenizer. The 197/5,798 split belongs to the corpus the measurement was made on. Say: *"The Part C tokenizer is trained on the tokenizer corpus plus the training set, 57,651 lines, to a 6,000-token vocabulary; the Part B submission trains on the 7,651-line tokenizer corpus alone. Both land at the same path, so the last script run wins."*

### C12 · The tie-breaking mechanism is subtler than "corpus order"

**Old claim (§3.4, Q77):** "`max(pair_freqs, key=pair_freqs.get)` returns the first maximal pair in dict insertion order… deterministic for a given corpus order."

**Status: right conclusion, incomplete mechanism.** The missing half: `pair_freqs` is a `defaultdict(int)` that is **mutated throughout training**, and the trainer *deletes* keys:

```python
pair_freqs[old_pair] -= word_freq
if pair_freqs[old_pair] <= 0:
    del pair_freqs[old_pair]
...
pair_freqs[new_pair] += word_freq     # re-inserted at the BACK of the dict order
```

A pair that drops to zero is deleted and, if it reappears later, is **re-inserted at the end** of the insertion order. So the tie-break order is not the initial first-seen order of the corpus; it is the initial order *as modified by the entire merge history*. Determinism still holds — same corpus and same order gives the same result every time — but the order is a dynamic property of the run, not a static property of the corpus. That is why the assignment asks for an explicit tie-break rule, and why the PDF's toy example can legitimately choose a different pair than this code does at the same step.

### C13 · One branch in the BPE trainer can provably never execute

**Old claim:** not mentioned.

**Status: a nice "do you know your own code?" answer.** In `train_one_iteration`:

```python
affected_words = list(pair_to_words.get(best_pair, []))
for word_tuple in affected_words:
    if word_tuple not in word_freqs:
        continue                       # ← can this ever fire?
```

**[verified] it cannot.** The guard would only fire if a word tuple in `affected_words` were deleted from `word_freqs` earlier in the same loop. Deletion happens only via `del word_freqs[word_tuple]` for a word being processed, and each word appears at most once in `affected_words` (it came from a `set`). The remaining possibility is that a *newly created* tuple collides with an as-yet-unprocessed affected word — and that is impossible, because **every member of `affected_words` contains `best_pair` by construction, while no newly created tuple contains `best_pair`**: the left-to-right non-overlapping scan merges every occurrence, and even for overlapping runs the result is pair-free (`("a","a","a") → ("aa","a")`; `("a","a","a","a") → ("aa","aa")`). So the branch is defensive only.

> **Interview angle:** this is a great thing to have noticed, because it demonstrates the invariant "affected words contain the pair; merged words do not" — which is exactly the invariant that makes the incremental algorithm correct.

### C14 · Overlapping pairs: the count the argmax maximises is not the number of merges

**Old claim:** the incremental-update proof was given correctly, but this subtlety was not.

**Status: missing, and it is the sharpest question you can be asked about BPE.** The initial counting pass counts **every adjacent position**:

```python
for i in range(len(word_tuple) - 1):
    pair_freqs[(word_tuple[i], word_tuple[i+1])] += word_freq
```

For the word `("a","a","a")` this records `pair_freqs[("a","a")] += 2`. But the merge scan is **left-to-right and non-overlapping**, so it performs only **one** merge, producing `("aa","a")`.

So for self-overlapping pairs, `pair_freqs` over-counts the merges that will actually happen, and the argmax can pick a pair on the strength of occurrences it will not be able to merge. **The invariant is still exact** — the update recomputes the affected word's pair contributions from scratch, subtracting all old pairs and adding all new ones — so the counts never drift. The imprecision is in the *greedy criterion*, not the bookkeeping.

**[verified]** this is a non-issue for this data in practice: self-overlapping pairs (X, X) require a doubled character, which in Devanagari text is rare, and it never affects correctness.

### C15 · Three robustness holes in the tokenizer

**Old claim:** some of this appeared in the limitations list; these three were missing or vague.

**[verified] all three by reading the code:**

1. **`decode` raises `KeyError` on an out-of-range id.** `token = self.id_to_token[id]` with a plain dict lookup. Feeding the model's `argmax` back into `decode` is safe (ids < V), but any off-by-one in a generation loop crashes rather than degrading.
2. **`decode` always drops the final character**, whether or not it is a trailing space (see C2). Round-trip consistency survives because full sentences end in a word, hence an `<|w|>`, hence a space to strip — but a decode of any *fragment* loses a character.
3. **`encode`'s cache writes are lost inside `multiprocessing`.** `encode` memoises new words into `self.word_cache`, but in `LMDataset.__init__` the tokenizer is pickled to each worker, so every worker mutates its **own copy** and all additions are discarded when the pool closes. The parent's cache is unchanged. Same in `evaluate_tokenizer.py`, which goes further and **reloads the tokenizer JSON from disk inside `encode_sentence` for every single sentence** — 7,651 loads of a large JSON file, which is why Part B evaluation is slow despite the cache existing. (That file is course code, not yours.)

### C16 · "Characters" means Unicode code points, and for Devanagari that is a real distinction

**Old claim (§3.3):** correctly noted that `tuple(word)` splits by code point. **The metrics were not connected to it.**

**Status: missing link.** Every character count in this project — the compression-ratio denominator `sum(len(sentence) for sentence in corpus)`, the BPC denominator `len(decoded)`, and the "3.47 chars/token" figure — counts **Python string length, i.e. Unicode code points.** For Devanagari, code points and the units a human would call characters diverge sharply:

| Written form | Code points | A reader would say |
|---|---|---|
| क | 1 (U+0915) | 1 character |
| का | 2 (क + ा) | 1 syllable |
| क्ष | 3 (क + ् + ष) | 1 conjunct |
| कों | 3 (क + ो + ं) | 1 syllable |

So **BPC for this project is bits per code point**, which is a *harder* (larger) number than bits per akshara would be, and it is not comparable to a BPC computed on Latin text where code points and characters coincide. Say this if anyone compares your BPC to an English-language figure.

### C17 · Device portability quirks

**[verified]** three lines that are CUDA-shaped in a file that advertises MPS and CPU support:

```python
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if torch.backends.mps.is_available() else "cpu")
...
scaler = torch.amp.GradScaler(device.type)     # "mps" is not a supported GradScaler device
...
torch.cuda.empty_cache()                       # called unconditionally, every epoch
```

`torch.cuda.empty_cache()` is a no-op without CUDA, so it is harmless. `GradScaler("mps")` is the fragile one: loss scaling exists for fp16's narrow range and is a CUDA-oriented mechanism; on MPS it is at best inert and at worst an error depending on the torch version. On CPU, `autocast("cpu")` uses **bfloat16**, which needs no scaler at all. So the AMP path is really CUDA-only in practice.

### C18 · The effective batch is tiny, and there is no gradient accumulation

**Old claim:** batch size was listed (16 windows) without comment.

**Status: missing context.** **[verified]** 16 × 256 = **4,096 tokens per optimiser step**. GPT-2 used ~0.5 M tokens per step; modern recipes use 0.5–4 M. At 4,096 tokens, the gradient is a very noisy estimate, which interacts badly with having **no warm-up and no gradient clipping**. There is no gradient accumulation anywhere in the loop, and a V100 32 GB could clearly hold more than 16 windows of 256 tokens for a 113 M model.

> **Interview angle:** "Would you change the batch size?" *"Yes — 4,096 tokens per step is very small, so the gradient is noisy and the 310 steps per epoch are each low-quality. With a 32 GB V100 I would raise the batch or accumulate gradients to reach tens of thousands of tokens per step, and move the cosine schedule to per-step so the smaller number of steps is still annealed smoothly."*

### C19 · There is no residual/output dropout

**Old claim (§1.10):** "dropout is applied to (1) token embeddings, (2) the attention probability matrix, (3) the FFN output."

**Status: correct, but the omission matters.** That list is exactly right **[verified]**, and what it *omits* is the fourth place GPT-2 puts dropout: on the **attention output projection** (`o_mat`) before the residual add. So the attention branch here writes into the residual stream undropped, while the FFN branch is dropped. That asymmetry is unintentional rather than principled, and it is a cheap ablation to mention.

### C20 · The staircase cosine ends exactly at η_min on the last epoch

**Old claim (§1.7):** the schedule was described correctly; this consequence was not stated.

**[verified]** `CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)` with `scheduler.step()` called once per epoch, after epoch *t*, means epoch *t* trains at

$$\eta_t = 10^{-5} + \tfrac{1}{2}\big(10^{-4}-10^{-5}\big)\Big(1+\cos\frac{\pi t}{30}\Big),\qquad t = 0,1,\dots,29$$

so epoch 0 runs at 1.00e-4, epoch 15 at 5.50e-5, epoch 29 at 1.0247e-5, and the schedule reaches exactly 1e-5 at t = 30 — one step past the last epoch. The practical effect: the final epochs all train at essentially the floor LR, which is the right shape for best-checkpoint selection.

### C21 · Two small numeric slips in the first edition

**[verified] by arithmetic:**

- **§4.3 says compression 0.2603 "≈ 3.84 characters per token"**, while the rest of the document says 3.77 and the code implies 3.47. All three are different quantities. 1/0.2603 = 3.842 is **characters per *billed* token**, where the evaluator's "billed" count is `total_tokens − n_sentences` (it subtracts one token per sentence, catching only one of the two specials). It is not the same as either chars-per-content-token (3.77) or chars-per-token (3.47). State which one you mean, every time.
- **§2.12 says "attention is O(T²) memory per head" and the model is "projection-bound, not attention-bound" for T < 6d.** Correct, and worth quantifying: **[verified]** per layer at T = 256, d = 1024, the QKVO projections cost 8Td² = 2.147 GFLOP, scores + AV cost 4T²d = 0.268 GFLOP, and the FFN costs 16Td² = 4.295 GFLOP. **Attention proper is 3.9 % of the per-layer FLOPs; the FFN alone is 64 %.** "Quadratic attention" is irrelevant at this context length, and saying so with the numbers is far stronger than saying it qualitatively.

## Carried forward unchanged

For the record, these claims in the first edition were checked here and are **correct**: the chain-rule/cross-entropy/KL derivation; the softmax-CE gradient *p − y*; the √d variance proof; the sinusoidal shift-as-rotation proof; the RoPE complex-number proof; the Adam bias-correction derivation; the AdamW parameter grouping by `p.dim() >= 2`; the cosine LR worked example (8.68e-5 at quarter, 5.5e-5 at half); the tanh soft-cap bound e^{2τ} = e³ ≈ 20; the tiny attention worked example (0.40/0.20/0.40); the left-padding NaN argument; the BPE incremental-update invariant proof; the per-block parameter count 12,601,088 and the total 113,098,752; the attention-matrix and FFN activation sizes; the 6ND ≈ 2.6 × 10¹⁶ FLOP estimate; and the `nn.Linear` (out, in) explanation of every transpose in `set_weights`.

---

# Part 1 · Foundations

Everything in this project rests on a handful of ideas. This part builds them one at a time. If you already know a section, read only its **Interview angle** box.

## 1.1 What a language model is

A **language model** assigns a probability to a sequence of tokens $x_1,\dots,x_T$. By the **chain rule of probability**, *any* joint distribution factorises exactly:

$$P(x_1,\dots,x_T) = \prod_{t=1}^{T} P(x_t \mid x_1,\dots,x_{t-1}).$$

A **causal** (autoregressive) LM models each factor $P(x_t \mid x_{<t})$ with a network that outputs a distribution over the vocabulary at every position. That is exactly what this model does: given `input_ids` of shape (B, T) it returns logits of shape (B, T, V), and position *t*'s logits are the prediction for token *t+1*.

> **ELI5:** Reading a sentence left to right and, at every word, betting on what comes next. A good model puts big bets on the right word.

> **Key idea:** The chain rule is not an approximation — it is an identity. The only modelling choice is *how* each conditional is computed. Causal masking (§2.5) is the mechanism that stops position *t* from seeing $x_{>t}$ and thereby cheating.

**What came before.** **n-gram models** approximate $P(x_t\mid x_{<t}) \approx P(x_t \mid x_{t-n+1:t-1})$ by counting. They fail through sparsity — most long contexts never occur, so you need smoothing (Kneser–Ney, backoff) — and they cannot share statistical strength between related words. Neural LMs share strength through embeddings: if भारत and देश have similar embeddings, what the model learns about one transfers to the other.

> **Interview angle:** *"Causal LM vs masked LM?"* Causal (GPT) predicts the next token from the left context only, and therefore defines a proper left-to-right probability of a sequence, which is what lets you generate and what lets you compute perplexity. Masked (BERT) predicts randomly masked tokens using both sides; it is better for understanding tasks but does not define a sequence probability. This project is causal.

## 1.2 Maximum likelihood and cross-entropy

Training maximises the likelihood of the training text, equivalently minimises the **negative log-likelihood**:

$$\mathcal{L}(\theta) = -\frac{1}{N}\sum_{t=1}^{N}\log p_\theta(x_t\mid x_{<t}).$$

Per position, if the true next token is $y$ and the model's distribution is $p$, the loss is $-\log p_y$ — which is exactly the **cross-entropy** between the one-hot target $q$ and $p$:

$$H(q,p) = -\sum_v q_v\log p_v = -\log p_y.$$

> **Maths / proof — why cross-entropy is the right objective.** For the true data distribution $q$ and the model $p$:
> $$H(q,p) = H(q) + D_{\mathrm{KL}}(q\,\|\,p).$$
> $H(q)$ is the irreducible entropy of the language and does not depend on $\theta$. $D_{\mathrm{KL}} \ge 0$ with equality iff $p = q$. Therefore minimising expected cross-entropy is exactly minimising the KL divergence to the truth.
> *Proof of $D_{\mathrm{KL}}\ge 0$ (Gibbs):* $-D_{\mathrm{KL}}(q\|p) = \sum_v q_v\log\frac{p_v}{q_v} \le \log\sum_v q_v\frac{p_v}{q_v} = \log\sum_v p_v = \log 1 = 0$, by Jensen's inequality since $\log$ is concave. Equality requires $p_v/q_v$ constant, i.e. $p = q$. ∎

**In this code:** `criterion = torch.nn.CrossEntropyLoss(ignore_index=0)` and

```python
loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
```

`CrossEntropyLoss` consumes **raw logits**, applies `log_softmax` internally with the log-sum-exp trick, gathers the target's log-probability, and averages over all positions whose label is not 0. With `reduction='mean'` (the default) the denominator is the **number of non-ignored elements**, not the total — which is why a padded batch still gets a correctly normalised loss. In Part C training there is no padding, so nothing is ignored and the denominator is exactly 16 × 256 = 4,096.

> **Worked example — the loss at initialisation [verified].** A fresh model outputs near-uniform probabilities over V = 6000, so the loss starts near $\ln 6000 = 8.699$ nats (PPL 6000, BPC 3.62). A **unigram** model — predict the corpus frequencies, ignore context entirely — reaches **[prior run]** 7.10 nats (PPL ≈ 1,212, BPC ≈ 2.95). Everything your model achieves below 7.10 is the measurable value of context.

> **Interview angle:** *"Why does `CrossEntropyLoss` take logits rather than probabilities?"* Numerical stability. Computing `log(softmax(z))` naively overflows on large logits and underflows on small probabilities; the fused form uses $\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}$ with $m=\max_j z_j$, which is safe. The Part A spec requires returning logits for the same reason.

## 1.3 Perplexity and bits-per-character

**Perplexity** is the exponentiated average NLL:

$$\mathrm{PPL} = \exp\Big(-\frac1N\sum_t \log p(x_t\mid x_{<t})\Big) = e^{\mathcal{L}}.$$

Interpretation: the model is as uncertain as if it were choosing uniformly among PPL options at each step — the "effective branching factor". Uniform over 6,000 tokens gives 6,000; a perfect model gives 1.

**Perplexity is tokenizer-dependent, and that is its central weakness.** A tokenizer with longer tokens makes fewer, individually harder predictions per sentence, so the per-token number shifts even though the model's description of the text has not changed. Two models with different tokenizers cannot be compared by perplexity at all. That is why this project also reports **bits-per-character**, which normalises by a tokenizer-independent unit:

$$\mathrm{BPC} = \frac{\sum_t \mathrm{NLL}_t\ (\text{nats})}{N_{\text{char}}\cdot\ln 2} = \frac{\mathcal{L}\cdot N_{\text{tok}}}{N_{\text{char}}\ln 2} = \frac{\log_2 \mathrm{PPL}}{\text{chars per token}}.$$

The $\ln 2$ converts nats to bits. The quantity has a real meaning: it is how many bits an ideal compressor built from this model would need per character of Hindi text.

> **Worked example [verified] — the corrected numbers (see correction C1).** On this data there are **3.47 characters per token** counting all tokens, which is the figure the code's BPC actually uses. So **BPC ≈ loss / 2.406 ≈ 0.4156 × loss**:
>
> | Loss (nats/token) | PPL | BPC |
> |---|---|---|
> | 8.699 (uniform over 6000) | 6,000 | 3.62 |
> | 7.10 (unigram) **[prior run]** | 1,212 | 2.95 |
> | 5.00 | 148.4 | 2.08 |
> | 4.00 | 54.6 | **1.66** |
> | 3.50 | 33.1 | 1.45 |
> | 3.00 | 20.1 | 1.25 |
>
> The first edition printed 1.53 for loss 4.0 by using 3.77 chars/token; the code divides by characters over **all** positions, so 3.47 is correct and the answer is 1.66.

> **Maths / proof — PPL ↔ BPC.** $\mathrm{BPC} = \dfrac{\mathcal{L}N_{\text{tok}}}{N_{\text{char}}\ln 2} = \dfrac{\mathcal{L}}{\ln 2}\cdot\dfrac{N_{\text{tok}}}{N_{\text{char}}} = \dfrac{\log_2\mathrm{PPL}}{\text{chars/token}}$, since $\log_2\mathrm{PPL} = \mathcal{L}/\ln 2$. ∎

> **Interview angle:** *"Your perplexity is X. Is that good?"* Never answer in the absolute. Answer relative to baselines — uniform 6,000 and unigram ≈ 1,212 on this data — then add that PPL is tokenizer-dependent and quote BPC for anything cross-model. Then mention the measurement conditions: teacher-forced, on held-out text, with the window boundaries fixed. Also note for Hindi specifically that BPC here is **bits per Unicode code point**, not per akshara (correction C16), so it is not comparable to a Latin-script BPC.

## 1.4 Softmax and its gradient

$$\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}.$$

Properties that this project depends on:

- Outputs are positive and sum to 1.
- **Shift invariance:** $\mathrm{softmax}(z + c\mathbf 1) = \mathrm{softmax}(z)$. This is what makes the max-subtraction trick exact, not approximate.
- **Masking works through the limit:** adding $-\infty$ to a logit gives it probability exactly 0, because $e^{-\infty}=0$. This is precisely how both the causal and padding masks operate.
- **A row of all $-\infty$ gives NaN**, because the normaliser is 0 and you compute 0/0. This is the left-padding failure mode in §2.5.

> **Maths / proof — the gradient of softmax + cross-entropy.** Let $p=\mathrm{softmax}(z)$ and $L = -\log p_y$. Write $\log p_y = z_y - \log\sum_j e^{z_j}$. Then
> $$\frac{\partial L}{\partial z_i} = -\mathbb 1[i=y] + \frac{e^{z_i}}{\sum_j e^{z_j}} = p_i - \mathbb 1[i=y],$$
> i.e. $\nabla_z L = p - y$ — "predicted minus target". Three consequences worth stating: it is **bounded in [−1, 1]**, so this loss cannot produce exploding gradients at the output layer; it is **zero exactly when the prediction is right with full confidence**; and it requires no special case for the target class.
> The Jacobian of softmax alone is $\partial p_i/\partial z_j = p_i(\delta_{ij}-p_j)$, which is near-zero whenever $p$ is near one-hot — the fact that motivates every logit-control technique in §2.3, §2.10 and §2.11. ∎

**Temperature.** $\mathrm{softmax}(z/T)$: $T<1$ sharpens, $T>1$ flattens, $T\to 0$ is argmax, $T\to\infty$ is uniform. The $1/\sqrt{d_h}$ in attention is exactly a fixed temperature of $\sqrt{d_h}$.

## 1.5 Neural network training in one page

1. **Forward pass** — compute predictions and the loss.
2. **Backward pass** — apply the chain rule backwards through the computation graph to obtain $\partial L/\partial\theta$ for every parameter. `loss.backward()` does this.
3. **Update** — the optimiser changes the parameters.
4. Repeat over **mini-batches**: the gradient on a batch is an unbiased but noisy estimate of the full-data gradient, and the noise scales like $1/\sqrt{B}$.

> **Maths / proof — why a gradient step reduces the loss.** First-order Taylor expansion around $\theta$ for a small step $\Delta$: $L(\theta+\Delta)\approx L(\theta) + \nabla L\cdot\Delta$. Choosing $\Delta = -\eta\nabla L$ gives $L(\theta - \eta\nabla L)\approx L(\theta) - \eta\|\nabla L\|^2$. Since $\|\nabla L\|^2\ge 0$, the loss decreases for small enough $\eta$ unless the gradient vanishes. Among all steps of equal length, $-\nabla L$ gives the largest first-order decrease (Cauchy–Schwarz). The expansion is only local, which is the mathematical reason too large a learning rate can increase the loss. ∎

**The PyTorch calls this project uses, and why each is there:**

| Call | Why |
|---|---|
| `optimizer.zero_grad()` | gradients **accumulate** by default, so they must be cleared each step. Omitting it silently sums gradients across steps. |
| `loss.backward()` | builds and consumes the backward graph |
| `optimizer.step()` | applies the update |
| `model.train()` / `model.eval()` | switches dropout on/off (and BatchNorm statistics, not used here). Forgetting `eval()` makes validation noisy and pessimistic. |
| `torch.no_grad()` | no graph is built, so validation uses far less memory |

**Train / validation / test.** Fit on train; choose hyper-parameters *and the checkpoint* on validation; report on test. Here the test set is hidden and held by the course. Selecting the checkpoint with the best validation loss is a form of **early stopping** — and note the consequence, which §4.9 returns to: because the checkpoint is chosen *on* the validation set, the reported validation loss is optimistically biased, and the hidden test number is the only unbiased one.

## 1.6 Optimisers: SGD, Adam, AdamW

**SGD with momentum:** $m \leftarrow \beta m + g$, $\theta \leftarrow \theta - \eta m$. Momentum averages out gradient noise and accelerates along consistently-signed directions.

**Adam** keeps running averages of the gradient and the squared gradient:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t},\quad \hat v_t = \frac{v_t}{1-\beta_2^t},\qquad \theta_t = \theta_{t-1} - \eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

PyTorch defaults, used unchanged here: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.

Intuition: dividing by $\sqrt{\hat v}$ gives every parameter its own effective learning rate, so parameters with persistently small gradients still move. The update magnitude is roughly $\eta$ regardless of gradient scale, which is why Adam is robust to bad loss scaling — and why it needs **decoupled** weight decay (below).

> **Maths / proof — why bias correction is needed.** $m_0 = 0$, so unrolling gives $m_t = (1-\beta_1)\sum_{i=1}^{t}\beta_1^{t-i}g_i$. If gradients are stationary with mean $\bar g$, then $\mathbb E[m_t] = (1-\beta_1)\bar g\sum_{i=1}^{t}\beta_1^{t-i} = \bar g(1-\beta_1^t)$, using the geometric sum. So $m_t$ is biased towards zero by exactly the factor $(1-\beta_1^t)$, severely at small $t$ ($t=1$: factor 0.1). Dividing by $1-\beta_1^t$ removes it. The same argument applies to $v_t$ with $\beta_2$ — and because $\beta_2 = 0.999$, its bias persists for ~1,000 steps, which is one of the two reasons warm-up is usually recommended. ∎

**Weight decay vs L2 — and why AdamW exists.** Classical L2 adds $\frac\lambda2\|\theta\|^2$ to the loss, so the gradient gains $+\lambda\theta$. Inside Adam that term then gets divided by $\sqrt{\hat v}$, so **parameters with large gradients receive less regularisation** — the opposite of the intent, and it couples the decay strength to the gradient scale. **AdamW** (Loshchilov & Hutter) decouples it:

$$\theta \leftarrow \theta - \eta\Big(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda\theta\Big),$$

applied directly, independent of the adaptive scaling. It behaves like true multiplicative shrinkage, and it makes $\eta$ and $\lambda$ roughly independent knobs.

**In this project [verified]:**

```python
decay_params    = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
no_decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
optimizer = torch.optim.AdamW([
    {"params": decay_params,    "weight_decay": 0.1},
    {"params": no_decay_params, "weight_decay": 0.0}], lr=1e-4)
```

The split is by **tensor rank**, which is the standard GPT-2/nanoGPT trick: everything 2-D or higher is a matrix (all `nn.Linear` weights, the embedding table, the LM head) and gets decay 0.1; everything 1-D is a bias or a LayerNorm gain/shift and gets none.

**[verified]** which parameters land where, for this model:

| Group | Tensors | Parameter count |
|---|---|---|
| decay (0.1) | embedding + LM head + 8 × (qkv 3,145,728 · o 1,048,576 · ffn-up weight 4,194,304 · ffn-down weight 4,194,304) | 12,288,000 + 8 × 12,582,912 = **112,951,296** |
| no decay (0.0) | 8 × (ln1 2,048 · ln2 2,048 · ffn_norm 8,192 · q/k/v_norm 3 × 256 · up bias 4,096 · down bias 1,024) + final LN 2,048 | 8 × 18,176 + 2,048 = **147,456** |

The two groups sum to 113,098,752 ✓, so **99.87 %** of the parameters are decayed. Why exclude the rest: decaying a LayerNorm gain towards 0 actively fights the normalisation it is there to perform, and biases are few, cheap, and carry little overfitting risk.

> **Interview angle:** *"Why AdamW over Adam?"* Decoupled decay is true shrinkage rather than a gradient term that the adaptive denominator distorts, so it generalises better and makes LR and decay independent. *"Why `p.dim() >= 2`?"* It is a one-line proxy for "is this a weight matrix", and it correctly excludes all norms and biases. *"Does it catch the embedding?"* Yes — `nn.Embedding.weight` is 2-D, so the embedding table **is** decayed here. Some recipes exclude embeddings deliberately; that is a legitimate ablation to mention.

## 1.7 Learning-rate schedules: cosine annealing

$$\eta_t = \eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\frac{\pi t}{T_{\max}}\Big).$$

With `CosineAnnealingLR(optimizer, T_max=30, eta_min=1e-5)`, $\eta_{\max}=10^{-4}$, and `scheduler.step()` called **once per epoch**:

> **Worked example [verified].**
>
> | Epoch *t* | LR |
> |---|---|
> | 0 | 1.000e-4 |
> | 5 | 9.33e-5 |
> | 7.5 | 8.68e-5 |
> | 10 | 7.75e-5 |
> | 15 | 5.50e-5 |
> | 20 | 3.25e-5 |
> | 25 | 1.67e-5 |
> | 29 | 1.025e-5 |
> | (30) | 1.000e-5 |

**Why cosine:** large steps early for fast progress, small steps late to settle into a minimum, with no discontinuities for the optimiser's momentum to react to. The flat tail at the end is what makes late checkpoints stable and comparable, which is helpful when you are selecting a checkpoint by validation loss.

**What is missing here:** almost every LLM recipe prefixes a **linear warm-up** over the first 1–2 % of steps. Two reasons: Adam's $\hat v$ is unreliable for the first $\sim1/(1-\beta_2) = 1000$ steps (§1.6), and early large updates can blow up attention logits before the network has organised itself. This project has no warm-up; it gets away with it because the peak LR is already small (1e-4), the network is pre-LN, and QK-norm bounds the attention logits (§2.11).

**[verified]** the schedule is also stepped per **epoch** rather than per **step**, so across 9,300 optimiser steps the LR takes only 30 distinct values — a staircase, not a curve. A per-step cosine with `T_max = 30 × 310 = 9,300` would be strictly smoother at no cost.

## 1.8 Normalisation: LayerNorm, with its backward pass

For one token's feature vector $x\in\mathbb R^d$:

$$\mu = \frac1d\sum_i x_i,\qquad \sigma^2 = \frac1d\sum_i(x_i-\mu)^2,\qquad \hat x_i = \frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad y_i = \gamma_i\hat x_i + \beta_i.$$

PyTorch `nn.LayerNorm(d, elementwise_affine=True)` with $\epsilon=10^{-5}$ and the **biased** variance (divide by $d$, not $d-1$). $\gamma$ starts at 1, $\beta$ at 0.

> **Maths / proof — the LayerNorm backward pass.** *(The first edition promised this derivation and never gave it.)* Let $g_i = \gamma_i\,\partial L/\partial y_i$ and $\sigma = \sqrt{\sigma^2+\epsilon}$. Then
> $$\boxed{\ \frac{\partial L}{\partial x_i} = \frac{1}{\sigma}\Big(g_i - \frac1d\sum_j g_j - \hat x_i\cdot\frac1d\sum_j g_j\hat x_j\Big)\ }$$
> *Derivation.* $\hat x_i$ depends on every $x_j$ through both $\mu$ and $\sigma$. Differentiating $\hat x_i = (x_i-\mu)/\sigma$:
> $$\frac{\partial \hat x_i}{\partial x_j} = \frac{1}{\sigma}\Big(\delta_{ij} - \frac1d\Big) - \frac{(x_i-\mu)}{\sigma^2}\frac{\partial\sigma}{\partial x_j},\qquad \frac{\partial \sigma}{\partial x_j} = \frac{x_j-\mu}{d\,\sigma} = \frac{\hat x_j}{d}.$$
> Substituting and using $(x_i-\mu)/\sigma = \hat x_i$ gives $\dfrac{\partial\hat x_i}{\partial x_j} = \dfrac1\sigma\Big(\delta_{ij} - \dfrac1d - \dfrac{\hat x_i\hat x_j}{d}\Big)$. Contracting with $g_i$ over $i$ yields the boxed result. The parameter gradients are the easy ones: $\partial L/\partial\gamma_i = (\partial L/\partial y_i)\hat x_i$ and $\partial L/\partial\beta_i = \partial L/\partial y_i$, summed over all tokens in the batch. ∎
>
> **Read the three terms.** The first is the plain pass-through. The second **removes the mean of the gradient**, and the third **removes the component of the gradient along $\hat x$**. So LayerNorm's backward pass **projects the incoming gradient orthogonal to both $\mathbf 1$ and $\hat x$**, then divides by $\sigma$.
>
> **Two consequences you can quote.** (i) **Scale invariance:** replacing $x$ by $cx$ leaves $y$ unchanged and multiplies $\partial L/\partial x$ by $1/c$ — the layer automatically compensates for the magnitude of its input, which is exactly why a pre-LN network tolerates a wide range of initialisation scales (and why the N(0,1) embedding init in correction C5 hurts less than it looks like it should). (ii) **No gradient in two directions:** the network cannot change the mean or the overall scale of a LayerNorm's input through that path, so those degrees of freedom are owned entirely by $\beta$ and $\gamma$.

**Comparisons:**

| Norm | Normalises over | Notes |
|---|---|---|
| **LayerNorm** | features of one token | independent of batch size and of padding; identical at train and test time; the right choice for variable-length sequences |
| **BatchNorm** | one feature across the batch | awkward for sequences (padding pollutes the statistics), depends on batch size, and needs separate train/test behaviour |
| **RMSNorm** | features, **no mean subtraction, no β** | $x/\mathrm{RMS}(x)\cdot\gamma$. Cheaper, similar quality, used by LLaMA — and, per correction C6, the form that **commutes with RoPE** |

**Where normalisation appears in this project [verified]:**

| Location | Module | Normalised dimension | Present in |
|---|---|---|---|
| before attention | `layer_norm1` | 1024 | both files |
| before the FFN | `layer_norm2` | 1024 | both files |
| at the very end | `final_layer_norm` | 1024 | both files |
| on q, per head | `q_norm` | 128 | Part C only |
| on k, per head | `k_norm` | 128 | Part C only |
| on v, per head | `v_norm` | 128 | Part C only |
| inside the FFN, after GELU | `ffn_norm` | 4096 | Part C only |

That is **seven** distinct normalisation sites per block in Part C, against three in Part A — an unusually heavily normalised architecture, which is the main reason it trains without warm-up or clipping.

> **Interview angle:** *"What does LayerNorm buy you?"* It fixes the scale of activations regardless of depth, which smooths the loss landscape and makes optimisation far less sensitive to the learning rate and the initialisation. The learned γ and β mean the network can undo the normalisation where that is useful, so it costs no expressiveness. Then add the backward-pass insight above — that it projects gradients orthogonal to $\mathbf 1$ and $\hat x$, making the layer scale-invariant — because almost nobody says that part.

## 1.9 Activations: GELU

$$\mathrm{GELU}(x) = x\,\Phi(x) = \frac{x}{2}\Big(1+\mathrm{erf}\big(x/\sqrt 2\big)\Big),$$

where $\Phi$ is the standard normal CDF. **[verified]** the code uses `nn.GELU()`, which is the **exact erf form** by default; GPT-2 used the tanh approximation $0.5x\big(1+\tanh[\sqrt{2/\pi}(x+0.044715x^3)]\big)$. For Part A, matching the reference to 1e-4 required using the same form as the reference, and the exact form was the one that matched **[prior run]**.

Intuition: a smooth ReLU. Read $x\Phi(x)$ as "multiply the input by the probability that a standard normal draw falls below it", so large positive inputs pass almost unchanged, large negatives are almost killed, and the transition is smooth. Unlike ReLU it is differentiable everywhere and has a small negative lobe (minimum ≈ −0.17 near x ≈ −0.75), so it has no dying-neuron failure mode.

Modern alternatives: **SwiGLU** — $\big(xW_1\odot\mathrm{swish}(xW_g)\big)W_2$ — is the current default in LLaMA-family models and usually beats GELU at equal parameter count, at the cost of a third weight matrix (so the hidden dimension is reduced to $\tfrac83 d$ to compensate).

## 1.10 Regularisation in this project

With 113 M parameters and 1.27 M tokens, this model can memorise its training set many times over. Every item below exists to fight that.

**Dropout, p = 0.3 [verified].** During training each element is zeroed with probability $p$ and survivors are scaled by $1/(1-p)$ ("inverted dropout"); at eval time the layer is the identity.

> **Maths / proof — why the $1/(1-p)$ scaling.** Let $m\sim\mathrm{Bernoulli}(1-p)$ and $\tilde x = x\,m/(1-p)$. Then $\mathbb E[\tilde x] = x\cdot\frac{\mathbb E[m]}{1-p} = x\cdot\frac{1-p}{1-p} = x$. So the expected activation is unchanged and no train/test rescaling is needed. The variance, however, is inflated: $\mathrm{Var}(\tilde x) = x^2\frac{p}{1-p}$, which at $p=0.3$ is $0.43x^2$ — substantial injected noise, which is the regularisation. ∎

Applied in exactly three places in Part C **[verified]**: (1) the token embeddings, in `LanguageModel.forward`; (2) the attention **probability matrix**, after softmax; (3) the FFN output, before the residual add. Note what is **absent**: dropout on the attention output projection before its residual add, which GPT-2 does have (correction C19).

Dropout on attention probabilities deserves a note: after dropout the rows no longer sum to 1, so the attention output is no longer a convex combination of values — though it remains **unbiased** in expectation, since $\mathbb E[\sum_j \tilde p_j v_j] = \sum_j p_j v_j$. Per-sample it can over- or under-weight the whole context.

**Weight decay 0.1** on all ≥2-D parameters via AdamW (§1.6).

**Token noise [verified].** In `LMDataset.reshuffle`, training only, each non-special input token is replaced by `<|UNK|>` with probability $1/V$. Labels are left clean. Corrected magnitude (C3): ≈ 0.039 corruptions per window, ≈ 195 per epoch. Its real function is to give the `<|UNK|>` embedding gradient at all, since the true OOV rate on this data is zero.

**Random window offsets [verified].** Each epoch, `reshuffle()` draws `offset = random.randint(0, 255)` and re-cuts the whole stream from there, so every token is seen with a different amount of preceding context and different window-mates each epoch. This is the strongest of the augmentations here because it changes *every* window, not 0.015 % of tokens. Cost: up to 255 tokens at the start and up to 255 at the end are dropped each epoch — ≈ 0.04 % of the data, irrelevant.

**Early stopping by checkpoint selection [verified].** Only the epoch with the lowest validation loss is written to `best_model.pt`.

> **Key idea:** Rank these by how much work they actually do. Random offsets and dropout 0.3 are doing the heavy lifting; weight decay is standard; checkpoint selection is what saves you from the inevitable overfitting upturn; token noise is a rounding error as regularisation and is really there to train one embedding.

## 1.11 Initialisation — what this project does and does not do

*(New in this edition; see correction C5.)*

**[verified]** there is no initialisation code anywhere in either model file. Every tensor keeps the PyTorch default:

| Layer type | Default scheme | Resulting std |
|---|---|---|
| `nn.Embedding(V, d)` | $\mathcal N(0,1)$ | 1.0 |
| `nn.Linear(in, out)` | $\mathcal U(-1/\sqrt{in},\,1/\sqrt{in})$ (Kaiming-uniform with $a=\sqrt5$) | $1/\sqrt{3\cdot in}$ |
| `nn.Linear` bias | $\mathcal U(-1/\sqrt{in},\,1/\sqrt{in})$ | — |
| `nn.LayerNorm` | γ = 1, β = 0 | — |

**[verified]** concrete values for this model: `qkv_mat` and `o_mat` (fan-in 1024) get std = 1/√3072 = 0.0180; FFN `up` (fan-in 1024) 0.0180; FFN `down` (fan-in 4096) 0.0090; the LM head (fan-in 1024) 0.0180. So the *linear* layers happen to land close to GPT-2's 0.02 — it is only the **embedding at std 1.0** that is far off, ~50× GPT-2's 0.02.

**What the standard recipe adds, and why.**

1. **Normal(0, 0.02) everywhere**, embeddings included.
2. **Scale the residual-branch output projections by $1/\sqrt{2L}$** — in this architecture, `o_mat` and FFN `down`, the two matrices that write into the residual stream.

> **Maths / proof — why residual projections need down-scaling.** Suppose each block writes an update $z^{(l)}$ into the stream with variance $\sigma^2$ per dimension, approximately independent across blocks. Then after $L$ blocks the stream is $x^{(L)} = x^{(0)} + \sum_{l=1}^L z^{(l)}$ and
> $$\mathrm{Var}\big(x^{(L)}\big) \approx \mathrm{Var}\big(x^{(0)}\big) + L\sigma^2,$$
> so the residual stream's scale grows like $\sqrt{L}$ with depth. Initialising the writing projections with std $\propto 1/\sqrt{2L}$ makes each $\sigma^2 \propto 1/(2L)$, cancelling the growth so that the stream's variance is depth-independent at initialisation. The factor 2 accounts for the two writes per block (attention and FFN). ∎
>
> **Why this project survives without it:** $L = 8$, so the growth factor is only $\sqrt{8} = 2.83$; and every block begins with a LayerNorm whose scale-invariance (§1.8) absorbs a constant factor on its input. At 8 layers it is a non-problem; at 48 layers it would not be.

> **Interview angle:** this is the single most likely gap for someone to find, so lead with it rather than being caught: *"I used PyTorch defaults — no custom init. That is defensible at 8 layers with pre-LN, since LayerNorm is scale-invariant and the residual stream only grows like √L, and the Linear defaults happen to sit near 0.02 anyway. The one genuinely off value is the embedding at std 1.0 versus GPT-2's 0.02. If I were scaling the depth up, the first change would be normal(0, 0.02) everywhere plus 1/√(2L) on `o_mat` and FFN `down`."*

## 1.12 Mixed precision training

```python
scaler = torch.amp.GradScaler(device.type)
with torch.amp.autocast(device.type):
    logits = model(input_ids, attention_mask)
    loss = criterion(logits.view(-1, V), labels.view(-1))
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**`autocast`** runs the operations that are safe in low precision — above all matrix multiplications and convolutions — in **float16**, which on a V100's Tensor Cores is roughly 2× the throughput and half the activation memory, while keeping numerically sensitive operations in **float32**: softmax, log-softmax, all reductions, LayerNorm, and the loss. Master weights stay fp32; only the compute is halved.

**Why a `GradScaler` is needed.** fp16 has a 5-bit exponent, so its smallest normal positive value is ≈ 6.1e-5 and subnormals bottom out near 6e-8. Gradients in a 113 M-parameter network routinely sit below that and **underflow to exactly zero** — the parameter then receives no update at all, silently. The scaler multiplies the loss by a large factor $S$ (starting at 65,536) before `backward()`, so by linearity every gradient is $S$ times larger and lands inside the representable range. Then:

- `scaler.step(optimizer)` **un-scales** the gradients (divides by $S$), **inspects them for inf/NaN, and skips the optimiser step entirely if any is found**;
- `scaler.update()` **halves** $S$ after an overflow and **doubles** it after a run of 2,000 clean steps — an automatic search for the largest safe scale.

> **Key idea:** the skipped steps are a feature, not a bug. Early in training a few steps are usually skipped while $S$ calibrates. If you ever see *many* skipped steps, the gradients themselves are diverging and the scaler is the messenger, not the cause.

**fp16 vs bf16.** bfloat16 has fp32's 8-bit exponent with fewer mantissa bits, so its *range* is the same as fp32 and underflow is a non-issue — which is why bf16 training needs no loss scaling at all. It requires Ampere or newer (A100/H100); a V100 is fp16-only, which is why this project uses a scaler.

**[verified]** portability caveat (correction C17): `GradScaler("mps")` is not meaningfully supported, and `autocast("cpu")` uses bf16 where a scaler is pointless. This AMP path is effectively CUDA-only.

> **Interview angle:** *"If you wanted gradient clipping with AMP, where exactly does it go?"* Between the backward and the step, **after explicitly un-scaling**:
> ```python
> scaler.scale(loss).backward()
> scaler.unscale_(optimizer)                                    # gradients now in true units
> torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
> scaler.step(optimizer)                                        # notices it is already un-scaled
> scaler.update()
> ```
> Clipping *scaled* gradients would compare a norm inflated by $S\approx 65536$ against a threshold of 1.0 and clip everything to nothing. This is the single most common AMP bug, and naming it is a strong signal.

## 1.13 Embeddings and the output head

**Embedding layer.** `nn.Embedding(V, d)` is a lookup table of shape (V, d); token id *i* returns row *i*. It is mathematically a one-hot vector times the matrix, but implemented as indexing, so the cost is a gather rather than a (V × d) matmul. **Gradients flow only to the rows that appeared in the batch** — which is exactly why the `<|UNK|>` row would never train without the token-noise trick (§1.10).

**LM head / unembedding.** `nn.Linear(d, V, bias=False)`, mapping each final hidden vector to V logits. **[verified]** no bias, matching the Part A spec.

**Weight tying.** Many models (GPT-2 included) set the output matrix to the transpose of the embedding matrix. **[verified]** this project does **not** tie them: Part A's spec supplied two separate matrices, `W_vocab` and `W_devocab`, and Part C kept that structure.

> **Interview angle:** *"Would weight tying have helped here?"* Probably yes, and you can quantify it: **[verified]** tying removes V·d = 6,144,000 parameters, 5.4 % of the model, and more importantly it adds a real inductive bias — a token's input and output representations become the same vector, so every time the model learns "this token is likely here" it also refines that token's input embedding. That matters most when data is scarce, which is precisely this project's situation (0.011 tokens per parameter). It is a cheap, high-expected-value experiment, and the honest answer is that the Part A spec's two-matrix structure is the reason it was not tried, not a considered decision.

---

# Part 2 · Transformer theory

## 2.1 From RNNs to attention

**RNNs** read tokens one at a time, carrying a hidden state $h_t = f(h_{t-1}, x_t)$. Three problems: computation is inherently **sequential**, so training cannot be parallelised over time; information from far back must survive many multiplications, giving vanishing or exploding gradients (LSTMs and GRUs mitigate but do not remove this); and the entire past is squeezed through one fixed-size vector, an information bottleneck.

**Attention** lets every position look directly at every other permitted position and take a content-weighted average of their information. The path length between any two tokens becomes **1**, and all positions are computed in parallel as matrix multiplications. The **Transformer** (Vaswani et al., 2017) is built entirely from attention plus position-wise feed-forward layers. A **decoder-only** Transformer keeps only causally-masked self-attention and trains on next-token prediction — exactly this project.

> **ELI5:** Instead of passing a note down a long line of people and hoping it survives (RNN), everyone in the room can look at everyone who spoke before them and decide whose words matter right now.

## 2.2 Scaled dot-product attention

For a sequence representation $X\in\mathbb R^{T\times d}$, one head computes

$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V\qquad (W_\bullet\in\mathbb R^{d\times d_h})$$
$$S = \frac{QK^\top}{\sqrt{d_h}}\in\mathbb R^{T\times T},\qquad A = \mathrm{softmax}(S+M),\qquad \mathrm{head} = AV\in\mathbb R^{T\times d_h}.$$

- **Query** = "what am I looking for"; **key** = "what do I contain, for matching"; **value** = "what I hand over if chosen".
- $S_{ij}$ is the compatibility of query *i* with key *j*. Row *i* of $A$ is a probability distribution over the positions *i* is allowed to attend to.
- $M$ is the additive mask: 0 where attention is permitted, $-\infty$ where it is not.

> **Worked example [verified].** $d_h=2$, three tokens. $q_3=(1,0)$; $k_1=(1,0)$, $k_2=(0,1)$, $k_3=(1,1)$. Scores: $q_3\!\cdot\! k_j/\sqrt2 = (0.7071,\,0,\,0.7071)$. Exponentials: $e^{0.7071}=2.028$, $e^0=1$, $e^{0.7071}=2.028$; normaliser 5.056. So $A_3=(0.401,\,0.198,\,0.401)$: token 3 takes 40 % of $v_1$, 20 % of $v_2$, 40 % of $v_3$. Note that $k_3$ ties with $k_1$ even though $k_3$ has a larger norm, because only the component along $q_3$ matters.

## 2.3 Why divide by √d_head — the proof

> **Maths / proof.** Assume the components of $q$ and $k$ are independent, zero-mean, unit-variance. Then $q\cdot k = \sum_{i=1}^{d_h} q_ik_i$. Each term has mean $\mathbb E[q_i]\mathbb E[k_i] = 0$ and variance $\mathbb E[q_i^2k_i^2] = \mathbb E[q_i^2]\mathbb E[k_i^2] = 1$. Independent terms add variances, so
> $$\mathrm{Var}(q\cdot k) = d_h,\qquad \mathrm{sd}(q\cdot k) = \sqrt{d_h}.$$
> Dividing by $\sqrt{d_h}$ restores unit variance **for any head size**, so the softmax operates in the same regime whether $d_h$ is 32 or 128. ∎

**Why it matters, concretely.** **[verified]** with $d_h=128$ as in Part C, un-scaled logits would have standard deviation $\sqrt{128}=11.31$. A softmax over logits with that spread is nearly one-hot, and its Jacobian $p_i(\delta_{ij}-p_j)$ is then near zero in every entry — so **gradients vanish through attention** and the attention pattern stops learning. Scaling keeps the logits at unit scale, where the Jacobian is healthy.

**[verified] in code:** `s = torch.matmul(q, k.transpose(-2, -1)) / self.d_head ** (1 / 2)` — note `d_head`, not `d_model`. Dividing by $\sqrt{d_{\text{model}}} = 32$ instead of $\sqrt{d_h}=11.31$ would be a 2.8× error in the temperature and is a classic from-scratch bug.

> **Interview angle:** one of the two or three most-asked Transformer questions. Give the variance argument in one sentence, then the consequence (saturated softmax → vanishing Jacobian), then the bonus: tanh soft-capping (§2.10) and QK-norm (§2.11) are two other mechanisms attacking the same quantity — the scale of the attention logits — and this project uses both.

## 2.4 Multi-head attention

Run $h$ heads in parallel, each with its own $W_Q^{(k)}, W_K^{(k)}, W_V^{(k)}\in\mathbb R^{d\times d_h}$ with $d_h = d/h$, then concatenate and mix:

$$\mathrm{MHA}(X) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W_O,\qquad W_O\in\mathbb R^{d\times d}.$$

- Different heads specialise: previous-token, syntactic-head, same-word-earlier, punctuation, induction heads, and so on.
- **The total cost equals one head of width $d$**, because each head is $d/h$ wide. Multi-head is free expressiveness, not extra compute.
- Why not one big head: a single softmax over width $d$ can only express **one** weighted average per position. $h$ heads give $h$ independent averages, so a position can simultaneously copy from the previous token *and* from the subject of the clause.

**The implementation in this code [verified].** One fused projection computes all heads' Q, K and V in a single matmul:

```python
self.qkv_mat = nn.Linear(d_model, 3 * d_model, bias=False)
...
q, k, v = self.qkv_mat(x).split(self.d_model, dim=-1)      # 3 × (B, T, d)
q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2) # (B, h, T, d_h)
...
v = v.transpose(1, 2).reshape(B, T, self.d_model)          # concatenate heads
v = self.o_mat(v)                                          # apply W_O
```

There is **no Python loop over heads or tokens**; `torch.matmul` on 4-D tensors batches over both the batch and head dimensions.

> **Key idea:** concatenating the per-head projections column-wise *is* a single $d\times d$ matrix. That identity is what makes the fused `qkv_mat` legitimate, and it is also what makes Part A's weight loading possible: the grader supplies $h$ separate per-head blocks, and `set_weights` reassembles them into one matrix (§4.4). If you can state this identity cleanly you can answer every question about both.

## 2.5 Causal masking and padding masks

**Causal mask.** Position *i* must not see positions $j>i$, or it could read the answer. Define $M_{ij}=0$ for $j\le i$ and $-\infty$ otherwise, and add before the softmax. **[verified] in code:**

```python
causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
s = s.masked_fill(causal_mask == 0, -torch.inf)
```

`tril` keeps the lower triangle **including the diagonal**, so a token may attend to itself — necessary, or position 0 would have an empty context and produce NaN.

**[verified]** the two files differ here: `model_parta.py` precomputes the mask once for 512 positions as a registered buffer and slices `[:T,:T]`, rebuilding only when T > 512; `model.py` calls `torch.tril` fresh on every forward (see corrections C7, C8).

**Why causal masking makes training efficient.** One forward pass over a 256-token window yields **256 next-token predictions simultaneously**, each using exactly its legal context. This is **teacher forcing**: the model is fed the true previous tokens rather than its own predictions. Without the mask you would need 256 separate forward passes.

**Padding mask.** Batched sequences of different lengths are right-padded with id 0, and `attention_mask` is 0 at the padding. **[verified]** the code blocks attention *to* padding keys, then zeroes the output at padded query rows:

```python
pad_mask = attention_mask.bool().view(B, 1, 1, T)      # broadcast over heads and query rows
s = s.masked_fill(pad_mask == 0, -torch.inf)
...
v = v * pad_mask.squeeze(1).transpose(-1, -2).float()  # (B, T, 1) broadcast over features
```

Shape trace for the second line **[verified]**: (B,1,1,T) → `squeeze(1)` → (B,1,T) → `transpose(-1,-2)` → (B,T,1), which broadcasts against (B,T,d). Correct. But see **correction C9**: that zeroing is cosmetic, because the residual add re-injects the pad embedding and the FFN biases make those positions non-zero again. Correctness comes entirely from the **key** masking, which guarantees padding cannot influence real positions.

> **Interview angle:** *"What breaks with left padding?"* With right padding, every real query row has at least one permitted key (itself), so no softmax row is entirely $-\infty$. With **left** padding, a padded query row at the start has *all* keys masked; softmax of an all-$-\infty$ row computes $0/0 = $ **NaN**, and NaN then propagates — note that NaN × 0 is still NaN, so even the subsequent zeroing does not rescue it, and one NaN in the residual stream poisons the entire batch's loss and gradients. Fixes: use a large finite negative number (−1e9) instead of $-\infty$; or mask query rows separately and overwrite their outputs; or simply never left-pad. **[verified]** in Part C training there is no padding at all (every window is exactly 256 tokens), so this path is only exercised by the format checker and Part A's grader.

## 2.6 Positional information: sinusoidal encodings, with proof

Self-attention is **permutation-equivariant**: permute the input tokens and the outputs permute identically, because nothing in $QK^\top$ knows about order. (The causal mask does leak *some* order information — each position sees a different number of predecessors — but explicit positions are standard; see Q on "NoPE" in Part 5.)

Part A uses the original additive sinusoidal encoding:

$$PE_{(p,2i)} = \sin\!\Big(\frac{p}{10000^{2i/d}}\Big),\qquad PE_{(p,2i+1)} = \cos\!\Big(\frac{p}{10000^{2i/d}}\Big),\qquad X^{(0)} = \mathrm{Embed}(ids) + PE.$$

**[verified] the code**, in `model_parta.py`:

```python
base_pow_2i_by_d = torch.exp(-(two_i / d_model) * torch.log(torch.tensor(10000.0)))
pos_into_exp = positions * base_pow_2i_by_d       # (max_len, d/2) angle matrix
position_encodings[:, 0::2] = torch.sin(pos_into_exp)
position_encodings[:, 1::2] = torch.cos(pos_into_exp)
```

Computing $10000^{-2i/d}$ as $\exp(-\frac{2i}{d}\ln 10000)$ is the numerically preferable route (a single exp rather than a large-base power). The table is precomputed for 512 positions as a buffer — no parameters, moves with `.to(device)`, saved in the state dict — sliced to the sequence length, and recomputed on the fly if T > 512.

> **Maths / proof — a shift by *k* is a fixed linear map.** Let $\omega = 10000^{-2i/d}$ for one frequency. By the angle-addition formulas,
> $$\begin{pmatrix}\sin\omega(p+k)\\ \cos\omega(p+k)\end{pmatrix} = \begin{pmatrix}\cos\omega k & \sin\omega k\\ -\sin\omega k & \cos\omega k\end{pmatrix}\begin{pmatrix}\sin\omega p\\ \cos\omega p\end{pmatrix}.$$
> The matrix depends **only on the offset $k$**, not on the absolute position $p$. So "shift by $k$" is one fixed rotation per frequency pair, a linear operation the network can learn to apply — which is the sense in which sinusoidal encodings "support relative positions". ∎
>
> Note carefully what this does **not** say: the attention score is not automatically a function of $p - q$ alone. The encoding merely makes relative reasoning *linearly accessible*. RoPE (§2.7) makes it exact.

Other properties: wavelengths form a geometric progression from $2\pi$ up to $10000\cdot2\pi$, so low dimensions oscillate fast (fine position) and high dimensions slowly (coarse position); the formula is defined for any length, so there is no learned table to run out of; and $PE_p\cdot PE_{p+k}$ depends only on $k$, decaying with $|k|$.

## 2.7 Rotary positional embeddings (RoPE), with proof

Part C (`parta/model.py`) **removes** the additive encoding entirely and instead **rotates queries and keys inside every attention layer** (Su et al., 2021; used by LLaMA, GPT-NeoX, Mistral, Qwen).

Split each $d_h$-dimensional query/key into pairs, and rotate pair *i* at position *m* by angle $m\theta_i$ with $\theta_i = 10000^{-2i/d_h}$:

$$\begin{pmatrix}q'_a\\ q'_b\end{pmatrix} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix}\begin{pmatrix}q_a\\ q_b\end{pmatrix}.$$

> **Maths / proof — the score depends only on relative position.** Identify each pair with a complex number $z = q_a + iq_b$; rotation by $m\theta$ is multiplication by $e^{im\theta}$. For a query at position $m$ and a key at position $n$, the pair's contribution to the dot product is
> $$\mathrm{Re}\big[(qe^{im\theta})\overline{(ke^{in\theta})}\big] = \mathrm{Re}\big[q\bar k\,e^{i(m-n)\theta}\big].$$
> Summing over pairs, and equivalently in matrix form using orthogonality $R_m^\top R_n = R_{n-m}$:
> $$\langle R_mq,\ R_nk\rangle = q^\top R_m^\top R_n k = q^\top R_{n-m}k = \langle q,\ R_{n-m}k\rangle.$$
> So the score is a function of the contents and of $m-n$ **only** — absolute position cancels exactly. ∎

**How the code does it — "rotate-half", GPT-NeoX convention [verified]:**

```python
class Positional_Encoding(nn.Module):          # despite the name, this builds RoPE angles
    def __init__(self, d_head):
        inv_freq = 1.0 / (10000 ** (torch.arange(0, d_head, 2).float() / d_head))  # (d_head/2,)
        self.register_buffer("inv_freq", inv_freq)
    def forward(self, T, device):
        t = torch.arange(T, device=device).float()
        freqs = torch.outer(t, self.inv_freq)   # (T, d_head/2) — angle m·θ_i
        return torch.cat([freqs, freqs], dim=-1)  # (T, d_head) — each angle duplicated

def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)                 # first half, second half
    return torch.cat([-x2, x1], dim=-1)

q = q * cos + rotate_half(q) * sin
```

**[verified]** the pairing is **(dimension *i*, dimension *i + d_h/2*)** — the two halves of the vector — not adjacent dimensions. Check the algebra: for a pair $(x_1, x_2)$ where $x_1$ is in the first half and $x_2$ the corresponding entry of the second half, `x * cos + rotate_half(x) * sin` produces

$$x_1' = x_1\cos\phi - x_2\sin\phi,\qquad x_2' = x_2\cos\phi + x_1\sin\phi,$$

which is exactly the rotation matrix above. The duplication `cat([freqs, freqs])` is what makes both halves see the same angle $\phi = m\theta_i$. **Which dimensions are paired does not matter** as long as queries and keys use the same convention — the proof only needs $R$ orthogonal and block-diagonal.

**Why RoPE over additive encodings:**

| Property | Sinusoidal (additive) | Learned absolute | RoPE |
|---|---|---|---|
| Relative-position awareness | linearly accessible, not exact | none built in | **exact** in the score |
| Applied where | once, at the input | once, at the input | **every layer, every head** |
| Parameters | 0 | V_pos × d | **0** |
| Works beyond trained length | yes | **no** | yes, degrading |
| Occupies the residual stream | **yes** | yes | **no** |

That last row is underrated: additive encodings consume capacity in the residual stream that must be carried through every layer, whereas RoPE injects position only into the Q·K interaction and leaves the stream purely semantic.

**[verified]** values are **not** rotated — only q and k. That is correct and principled: position should determine *where* a head looks, not *what* content gets copied once chosen.

> **Interview angle:** *"Explain RoPE in two sentences."* Rotate each 2-D slice of the query and key by an angle proportional to the token's position, with a different frequency per slice. Because rotations compose and are orthogonal, the dot product of a rotated query and a rotated key depends only on the difference of their positions — so you get exact relative-position-aware attention with zero parameters.

## 2.8 The Transformer block: residuals, pre-LN vs post-LN

**[verified]** the block in both files is **pre-LN**:

$$Z_1 = \mathrm{MHA}(\mathrm{LN}_1(X)),\quad X \leftarrow X + Z_1,\qquad Z_2 = \mathrm{FFN}(\mathrm{LN}_2(X)),\quad X\leftarrow X+Z_2,$$

followed, after the last block, by a final LayerNorm and the LM head:

```python
def forward(self, x, attention_mask):
    after_attention = self.multi_head_attention(self.layer_norm1(x), attention_mask)
    x = x + after_attention
    after_ffn = self.ffn(self.layer_norm2(x))
    x = x + after_ffn
    return x
```

**Residual connections** give the gradient an identity path. For $X^{(l)} = X^{(l-1)} + Z(X^{(l-1)})$,

$$\frac{\partial X^{(l)}}{\partial X^{(l-1)}} = I + \frac{\partial Z}{\partial X^{(l-1)}},$$

so the backward signal reaches early layers through the $I$ term without being multiplied through a chain of Jacobians — the mechanism that makes deep stacks trainable at all. They also support the **residual stream** reading: each block *reads* from a shared per-token vector and *writes an additive update* back, rather than transforming it wholesale.

**Post-LN** (the original 2017 paper) puts the norm on the residual path itself: $X \leftarrow \mathrm{LN}(X + \mathrm{Sublayer}(X))$. The identity path is then interrupted by a normalisation at every layer, gradients near the output can be large, and training is unstable without careful warm-up. **Pre-LN** keeps the residual path clean, trains stably at larger learning rates and without warm-up, and is what GPT-2/3, LLaMA and this project use.

**Pre-LN requires the final LayerNorm.** Because nothing ever normalises the residual stream itself, its scale grows with depth (§1.11), so the LM head must be fed a normalised vector. **[verified]** `self.final_layer_norm` is present in both files; removing it would be a real bug, not a stylistic choice.

> **Interview angle:** *"Why pre-LN?"* Clean identity path for gradients, hence stable training without a carefully tuned warm-up — which is precisely why this project can omit warm-up. Then add the trade-off: pre-LN's residual stream grows with depth, which is why you need the final LN and why very deep pre-LN models still want 1/√(2L) init scaling.

## 2.9 The feed-forward network

Applied independently and identically at each position:

$$\mathrm{FFN}(x) = \mathrm{GELU}(xW_{up}+b_{up})W_{down}+b_{down},\qquad W_{up}\in\mathbb R^{d\times 4d},\ W_{down}\in\mathbb R^{4d\times d}.$$

- **Division of labour:** attention moves information *between* positions; the FFN processes information *within* a position. Neither can do the other's job, which is why the alternation matters.
- **[verified]** the FFN holds **two thirds of each block's parameters** here: its two weight matrices are 4,194,304 each, so 8,388,608 of the 12,582,912 decayed parameters per block — exactly 66.67 %, against 33.33 % for attention's `qkv` + `o`.
- The 4× expansion is the standard choice. It is often read as a **key-value memory**: $W_{up}$'s rows are keys matched against the input, GELU gates them, and $W_{down}$'s rows are the values summed into the output.
- **[verified]** the Part C version adds a LayerNorm on the 4d hidden activations and dropout on the output:

```python
def forward(self, x):
    return self.dropout(self.down(self.ffn_norm(self.gelu(self.up(x)))))
```

A norm placed *inside* the FFN, after the non-linearity, is the idea behind **NormFormer** (Shleifer et al., 2021), which adds extra norms to improve gradient flow and stability. **[verified]** `ffn_norm` is `nn.LayerNorm(4096)`, contributing 8,192 parameters per block.

## 2.10 Tanh soft-capping of attention logits

The `tanh-clipped` mode (Part A spec, `"mode": "tanh-clipped"`, `"tau": 1.5`):

$$S \leftarrow \tau\tanh(S),$$

applied **after** the $1/\sqrt{d_h}$ scaling and **before** masking. **[verified] in code:** `if self.tanh_clip: s = self.tau * torch.tanh(s)`, and the two `masked_fill` calls come after it.

**Why the order is not negotiable.** $\tanh(-\infty) = -1$, so if you masked first, every masked position would become $-\tau$ — a perfectly finite score — and masked positions would receive real attention weight. With $\tau = 1.5$, a masked position would get weight $e^{-1.5}$ relative to a neutral one: a catastrophic, silent correctness bug that still produces plausible-looking outputs. Masking after the tanh keeps them at exactly $-\infty$, hence exactly zero probability.

**What soft-capping buys:**

- Every logit is smoothly squashed into $(-\tau, +\tau)$.
- **[verified]** the attention distribution can never collapse: the ratio of the largest to the smallest weight in a row is at most $e^{s_{\max}-s_{\min}} \le e^{2\tau} = e^{3} = 20.1$. With $T = 256$ keys, that bounds the maximum attention weight on any single token at roughly $20/(20 + 255) \approx 7.3$ % — attention is forced to stay very diffuse.
- It prevents attention-logit blow-up, a documented instability in large models, while staying differentiable (unlike hard clipping).
- Gemma 2 uses the same mechanism, with much larger caps (50 for attention logits, 30 for final logits) — chosen so the cap bites only on outliers.

**Gradient:** $\frac{d}{ds}\tau\tanh s = \tau\,\mathrm{sech}^2 s = \tau(1-\tanh^2 s)$, which → 0 as $|s|$ grows. So very confident scores stop receiving gradient: the cap is self-limiting, which is both the safety property and the reason a small $\tau$ is a strong constraint.

> **Interview angle:** $\tau=1.5$ is *tiny* relative to typical practice. State the consequence honestly: it does not merely clip outliers, it fundamentally forces diffuse attention. It was a spec requirement for Part A, not a design choice, and Part C trains in `"standard"` mode **[verified from `CONFIG`]**.

## 2.11 QK-norm (and V-norm)

**[verified]** Part C applies `nn.LayerNorm(128, elementwise_affine=True)` to queries and keys **per head**, and also to values:

```python
q = self.q_norm(q * cos + rotate_half(q) * sin)
k = self.k_norm(k * cos + rotate_half(k) * sin)
v = self.v_norm(v)
```

**Why QK-norm.** The attention logit $q\cdot k/\sqrt{d_h}$ grows with the norms of $q$ and $k$. During training those norms tend to drift upwards, the softmax saturates, attention entropy collapses towards one-hot, the Jacobian vanishes (§1.4), and the loss spikes. Normalising $q$ and $k$ bounds each logit directly: with unit-RMS vectors in $d_h$ dimensions, Cauchy–Schwarz gives $|q\cdot k| \le \|q\|\|k\| = d_h$, so

$$\Big|\frac{q\cdot k}{\sqrt{d_h}}\Big| \le \sqrt{d_h} = \sqrt{128} = 11.31,$$

modulated by the learned gains. That is a hard ceiling that does not drift. QK-norm is used in ViT-22B, OLMo 2 and Gemma 3, and it is a large part of why this project can train **without gradient clipping and without warm-up**.

**The ordering issue, stated precisely (correction C6).** The textbook order is project → **norm** → **RoPE**; this code does project → **RoPE** → **norm**. Decomposing LayerNorm:

| LayerNorm component | Commutes with the RoPE rotation? |
|---|---|
| division by RMS / σ | **yes** — rotations are orthogonal, so $\|Rx\| = \|x\|$ and the scalar is rotation-invariant |
| subtraction of the mean, $(I - \tfrac1d\mathbf{1}\mathbf{1}^\top)$ | **no** — $R\mathbf 1 \ne \mathbf 1$ |
| per-dimension gain $\mathrm{diag}(\gamma)$ | **no**, unless γ is equal within each rotated pair |

So the exact relative-position property survives normalisation **if and only if** the norm has no mean subtraction and no free per-dimension gain — i.e. **RMSNorm with γ = 1 would commute exactly**. This code uses full LayerNorm with a free γ, so both breaking terms are present and the score is no longer a pure function of $m-n$. It still carries strong position information and trains well, but the clean guarantee is gone.

**V-norm** is unusual — it is not standard in published models. It bounds the scale of what each head writes into the residual stream. It is harmless and arguably helpful given the heavy-regularisation theme, but **do not present it as a known technique**: present it as an experiment, and say it deserves an ablation.

> **Interview angle:** *"Your QK-norm comes after RoPE. Is that a bug?"* *"Not a crash, but it is not the standard order. Precisely: the RMS division commutes with the rotation because rotations preserve norms, so what actually breaks the relative-position guarantee is LayerNorm's mean subtraction and its per-dimension gain. RMSNorm with a tied gain would commute exactly. So the fix is either to reorder — norm, then rotate — or to switch to RMSNorm, which is what models combining RoPE and QK-norm actually use."* That answer is better than the question expects.

## 2.12 Complexity, memory and the KV cache

For sequence length $T$, width $d$, $h$ heads, $L$ layers, per layer and per sequence, forward only:

| Component | FLOPs | At T=256, d=1024 **[verified]** | Share |
|---|---|---|---|
| Q, K, V, O projections | $8Td^2$ | 2.147 GFLOP | 32.0 % |
| Scores $QK^\top$ and $AV$ | $4T^2d$ | 0.268 GFLOP | **4.0 %** |
| FFN (up + down) | $16Td^2$ | 4.295 GFLOP | **64.0 %** |
| **total per layer** | $24Td^2 + 4T^2d$ | **6.711 GFLOP** | 100 % |

> **Key idea [verified]:** at this context length, "quadratic attention" is a 4 % line item and the FFN is two thirds of the compute. The crossover where attention FLOPs match the projection+FFN FLOPs is $4T^2d = 24Td^2$, i.e. $T = 6d = 6{,}144$. With $T = 256$ this model is nowhere near attention-bound. Saying this *with the numbers* is far stronger than the usual hand-wave about quadratic cost.

- **Memory.** The attention matrix is $hT^2$ per layer per sequence — **[verified]** $8\times256^2 = 524{,}288$ values per sequence, ×16 for the batch = 8.39 M values = 16.8 MB in fp16, and it must be **kept for the backward pass**. FFN hidden activations are $16\times256\times4096 = 16.8$ M values = 33.6 MB fp16 per layer. Logits are $16\times256\times6000 = 24.6$ M values = 49.2 MB fp16. Summing the stored activations across 8 layers gives roughly 0.4–0.5 GB, plus parameters (113.1 M × 4 B = 452 MB fp32) plus AdamW state (2 × 452 MB) plus fp32 gradients (452 MB) ≈ **1.8 GB of fixed state** — comfortable in 32 GB, and the reason a much larger batch would fit (correction C18).
- **Training FLOPs ≈ 6ND** (2 forward, 4 backward, per parameter per token). **[verified]** $6\times1.131\times10^8\times3.81\times10^7 = 2.59\times10^{16}$ FLOPs for the full 30 epochs. At a realistic 30 TFLOP/s on a V100 in fp16 that is **≈ 14 minutes of pure compute** — so the 6-hour budget is dominated by data loading, Python overhead and the per-step launch overhead discussed in corrections C7 and C10, not by mathematics.
- **KV cache (inference).** When generating token by token, keep each layer's past K and V instead of recomputing them. Each new token then costs $O(Td)$ attention instead of $O(T^2d)$ for a full re-run. Memory cost: $2\cdot L\cdot T\cdot d$ values = **[verified]** $2\times8\times256\times1024 = 4.19$ M values per sequence, 8.4 MB in fp16. Not implemented here (there is no generation code), but expected knowledge.
- **Efficient attention variants worth naming:** FlashAttention (exact, IO-aware tiling, never materialises the $T\times T$ matrix in HBM); sparse and sliding-window attention; linear attention; and multi-query / grouped-query attention (share K and V across heads or head groups to shrink the KV cache for decoding).

## 2.13 Decoding and generation

To generate: feed a prompt, take the logits at the last position, convert to a token, append, repeat until `<|EOS|>` or a length cap.

| Strategy | How | Character |
|---|---|---|
| **Greedy** | argmax | deterministic, often degenerate and repetitive |
| **Temperature** | sample from $\mathrm{softmax}(z/T)$ | one knob for diversity |
| **Top-k** | renormalise over the k most likely, then sample | caps the tail, but k is context-insensitive |
| **Top-p (nucleus)** | renormalise over the smallest set with cumulative mass ≥ p | adapts to how peaked the distribution is; the usual default |
| **Beam search** | keep the B best partial sequences | good for translation and other low-entropy tasks; produces bland text for open-ended generation |

Also worth naming: **repetition / presence penalties**, and the **exposure bias** problem — training is teacher-forced on ground-truth prefixes, but generation consumes the model's own output, so errors compound in a regime the model never saw.

**[verified]** this repository has **no generation script**; evaluation is purely perplexity. Writing a `generate()` with a KV cache and top-p sampling is the single most natural follow-up to propose, and it is a good answer to "what would you do next?".

---

# Part 3 · Tokenisation, Hindi, and the language the code is written in

## 3.1 Words vs characters vs subwords

A model needs a finite vocabulary of integer IDs. Three families:

| Scheme | Pros | Cons |
|---|---|---|
| **Word-level** | short sequences, linguistically meaningful units | enormous vocabulary; **out-of-vocabulary** words for anything unseen; Hindi is morphologically rich (करना, करता, करती, करते, करेंगे, करवाना…) so the vocabulary explodes and each form is learned separately |
| **Character-level** | tiny vocabulary, no OOV | very long sequences (and attention is quadratic); the model must learn spelling from scratch; far more compute per sentence |
| **Subword** (BPE, WordPiece, Unigram) | frequent words become single tokens, rare words decompose into meaningful pieces, no OOV if every character is in the base vocabulary | needs training; segmentations can be linguistically odd; token boundaries are a modelling artefact |

> **ELI5:** Subwords are Lego. Common shapes come pre-assembled as whole words; rare shapes you build out of smaller bricks; and you can always build *something*, because you still have the single bricks.

> **Key idea:** the choice is a compute/statistics trade-off. Bigger vocabulary → shorter sequences (cheaper attention, more context per window) but a larger embedding and softmax, and fewer examples per token (worse-trained rare embeddings). For 1.27 M tokens of training data, 6,000 is a defensible middle.

## 3.2 Byte Pair Encoding — the algorithm

BPE (Gage 1994 for compression; Sennrich et al. 2016 for NMT) learns merges greedily:

1. Initialise the vocabulary with all characters, plus special tokens. Represent each word as a sequence of characters (here with an end-of-word symbol appended).
2. Count every adjacent pair of symbols across the corpus, **weighted by word frequency**.
3. Merge the most frequent pair everywhere into a new symbol; record the merge rule; add the symbol to the vocabulary.
4. Repeat until the vocabulary reaches the target size.

**Encoding new text** replays the learned merges **in the order they were learned**. **Decoding** concatenates the symbol strings.

> **Key idea — why the order matters.** Merge rule 400 may be defined over a symbol that only exists because rules 1–399 ran. Applying rules out of order, or applying only some of them, produces a different segmentation. BPE is therefore **not** longest-match tokenisation: it is a deterministic replay of a merge history. This is the single most misunderstood thing about BPE.

> **Worked example — the toy corpus, as *this* code handles it.** Corpus: `low low low lower lower newest newest newest newest widest widest widest`. Word counts: low 3, lower 2, newest 4, widest 3. Every word gets `<|w|>` appended, so `low` is `('l','o','w','<|w|>')`.
>
> Initial pair counts include: (e,s) → 4 + 3 = 7 (in newest and widest), (s,t) → 7, (t,`<|w|>`) → 7, (l,o) → 3 + 2 = 5, (o,w) → 5, (w,`<|w|>`) → 3, (w,e) → 2 + 4 = 6, …
>
> Merge 1 is **(e,s)** with 7. After it, (s,t) has vanished and the new pair (es,t) also has count 7 — a **tie** with (t,`<|w|>`), which also has 7. `max(pair_freqs, key=pair_freqs.get)` returns whichever key sits **earlier in the dict's insertion order**, and per correction C12 that order is the initial first-seen order as modified by every deletion and re-insertion so far. In this code that resolves to **(t,`<|w|>`)**; the assignment PDF's worked example picks (es,t) at the same step. **Neither is wrong** — it is a genuine tie — which is exactly why the assignment asks for an explicit, documented tie-break rule. **[prior run]** the full learned order was (e,s), (t,`<|w|>`), (es, t`<|w|>`), (l,o), (lo,w), (n,e), (ne,w).
>
> Then `encode("lowest")` → `['low', 'est<|w|>']`. Observe that the end-of-word marker becomes **part of** tokens: `est<|w|>` (word-final) and `est` (word-internal) are *different tokens*, which is the whole point of the marker.

**Variants worth being able to distinguish:**

| Variant | Merge criterion / construction | Notes |
|---|---|---|
| **BPE** | most frequent adjacent pair | this project |
| **Byte-level BPE** (GPT-2) | same, but base vocabulary = the 256 bytes | **never any OOV**, even for emoji; but a Devanagari code point is 3 UTF-8 bytes, so sequences for Hindi are much longer unless the vocabulary is large |
| **WordPiece** (BERT) | the pair maximising likelihood gain, scored $\frac{c(ab)}{c(a)c(b)}$ | prefers pairs that are *surprisingly* frequent, not merely frequent |
| **Unigram LM** (SentencePiece) | start from a large vocabulary and **prune** by likelihood loss | supports sampling multiple segmentations (subword regularisation) |
| **SentencePiece** framing | treats input as a raw stream with space as a visible symbol `▁` | no pre-tokenisation step needed at all |

> **Interview angle:** *"Why BPE rather than Unigram?"* BPE is simple, fast, deterministic and good enough; Unigram gives a probabilistic model over segmentations and supports subword regularisation, which helps on small data. On 1.27 M tokens, subword-regularisation sampling is a genuinely plausible win — mention it as an experiment.

## 3.3 Hindi and Devanagari — what actually makes this hard

- **Script.** Devanagari is an **abugida**: each consonant carries an inherent "a" vowel, and other vowels are written as **matras** attached to the consonant — क (ka), का (kā), कि (ki), की (kī), के (ke), को (ko).
- **Unicode.** A visible syllable (an **akshara**) is usually several **code points**: consonant + matra, or consonant + **virama/halant** (्) + consonant for a conjunct, e.g. क्ष = क + ् + ष. Add anusvara (ं), chandrabindu (ँ) and nukta (़). **[verified]** `tuple(word)` splits by code point, so BPE's base vocabulary is code points and the tokenizer must **learn** to glue aksharas back together.
- **What the first merges reveal.** **[prior run]** the earliest merges learned on this corpus were (े,`<|w|>`), (ा,`<|w|>`), (ी,`<|w|>`), (र,`<|w|>`), (ं,`<|w|>`), (क, े`<|w|>`) → "के ", (।,`<|w|>`), (म,े) → "मे", (्,र) → "्र" (the r-conjunct), (ह,ै) → "है". Read that list: the most frequent adjacent pairs in Hindi are **grammatical endings at word boundaries** and the **danda** (। , sentence end). The tokenizer rediscovers Hindi morphology from frequency alone, which is a lovely thing to be able to say in an interview.
- **Morphology.** Postpositions are written as separate words (का, की, के, में, से, ने, को); verbs inflect for gender, number and tense; compound verbs abound; and news Hindi is full of English loanwords transliterated into Devanagari (टीम इंडिया, रिपोर्ट).
- **Normalisation.** The same visible text can have different code-point sequences (nukta composed vs decomposed, matra ordering). **[verified]** this code performs **no Unicode normalisation** (no NFC/NFKC), so visually identical strings can tokenise differently and will occupy different vocabulary entries. A production tokenizer would normalise first. The data even contains malformed stacked-matra sequences.
- **Compression.** **[prior run / verified arithmetic]** ≈ 3.47 characters (code points) per token over all tokens, 3.77 per content token; many common words (भारत, की, राजधानी, नई, दिल्ली, है।) are single tokens.

> **Interview angle:** *"What is hard about tokenising Hindi?"* Four things, in order of importance: (1) multi-code-point aksharas, so a naive character split cuts consonants away from their matras and the tokenizer has to relearn the writing system; (2) rich morphology, which inflates a word-level vocabulary and makes subwords genuinely necessary; (3) **Unicode normalisation**, because the same string has multiple encodings and nothing here normalises; (4) mixed scripts and loanwords. Then the sharp comparative point: **byte-level BPE is a worse fit for Hindi than for English**, because each Devanagari code point is 3 UTF-8 bytes, so byte-level sequences are ~3× longer before merges and you need a much bigger vocabulary to recover — which is why character-level BPE is a reasonable choice here despite giving up the no-OOV guarantee.

## 3.4 Python and PyTorch, as used in this codebase

*(Written for someone whose main language is C++.)*

**Python idioms:**

| Idiom | What it does, and the trap |
|---|---|
| `tuple(word)` | string → tuple of code points. Tuples are **hashable**, so they can be dict keys (`word_freqs[word_tuple]`); lists cannot. This is why words are represented as tuples throughout. |
| `collections.defaultdict(int)` / `(set)` | missing keys are created on access with 0 / an empty set. **Trap:** *reading* a missing key also creates it, so `if d[k]:` silently grows the dict. This code relies on `del` to remove zeroed entries, which is what makes correction C12's insertion-order subtlety real. |
| `max(d, key=d.get)` | the key with the largest value. **Ties go to the first key in iteration order**, and Python dicts preserve insertion order (3.7+), so the result is deterministic — but see C12 for what that order actually is. |
| `str.split(" ")` vs `str.split()` | **critically different.** `split(" ")` splits on each single space, so `"a  b"` → `['a','','b']` — an empty string survives. `split()` collapses all whitespace runs and drops empties. **[verified]** this code uses `split(" ")` everywhere, and that choice is what makes multiple spaces round-trip losslessly. |
| `multiprocessing.Pool.imap(f, iterable, chunksize)` | parallel map across processes; arguments are **pickled** to workers. **[verified]** this code sends `(sentence, tokenizer)` pairs, so the whole tokenizer (including its large `word_cache`) is pickled **per sentence** — simple but wasteful, and cache mutations in workers are discarded (correction C15). |
| `json.dump(..., ensure_ascii=False)` | writes Devanagari as readable UTF-8 instead of `\uXXXX` escapes. **[verified]** JSON keys are always strings, which is why `load` rebuilds `id_to_token` with `int(v)` and why only `token_to_id` is saved, not both directions. |
| `if __name__ == "__main__":` | required here, not optional: macOS and Windows use the `spawn` start method, which re-imports the module in each worker. Without the guard, `Pool` would recursively spawn processes. |

**PyTorch, every call this project uses:**

| Call | Role here |
|---|---|
| `nn.Module`, `__init__`, `forward` | layers declared in `__init__`, computation in `forward`; calling `model(x)` runs `forward` plus hooks — never call `.forward()` directly |
| `nn.ModuleList` | holds the 8 blocks so their parameters are **registered**. A plain Python list would make them invisible to `.parameters()` and they would never train — a classic silent bug |
| `register_buffer(name, t)` | non-trainable state that moves with `.to(device)` and **is saved in `state_dict`** (see correction C8). Used for the sinusoid table, the causal mask, and RoPE's `inv_freq` |
| `nn.Linear(in, out, bias)` | stores `weight` with shape **(out, in)** and computes $xW^\top$. **This single fact is the root of every transpose in `set_weights`** |
| `nn.Embedding(V, d)` | table of shape (V, d); gradients reach only the rows used in the batch |
| `.view` / `.reshape` / `.transpose` / `.contiguous` | `view` requires contiguous memory; after a `transpose` the tensor is a non-contiguous view, so you need `reshape` (or `.contiguous().view(...)`). **[verified]** the code uses `view` to split heads (contiguous) and `reshape` to merge them (post-transpose) — exactly right |
| `torch.matmul` on 4-D tensors | batched matmul over the leading (B, h) dimensions; this is what removes the loop over heads |
| `masked_fill(mask, value)` | writes `value` where the mask is True |
| `torch.tril` | lower-triangular matrix, the causal mask |
| `torch.outer(a, b)` | outer product; builds RoPE's (T, d_h/2) angle matrix |
| `x.chunk(2, dim=-1)` | splits into the two halves that `rotate_half` needs |
| `pad_sequence(list, batch_first=True, padding_value=0)` | right-pads a list of 1-D tensors into (B, T_max) |
| `torch.no_grad()` + `param.copy_(...)` | copy weights in place without autograd recording writes to leaf parameters — which would otherwise raise |
| `torch.amp.autocast`, `torch.amp.GradScaler` | mixed precision (§1.12) |
| `Dataset` / `DataLoader(shuffle, batch_size, collate_fn, drop_last)` | batching; `collate_fn` turns a list of samples into batch tensors |
| `state_dict` / `load_state_dict` / `torch.save` | checkpointing; `best_model.pt` holds `model_state_dict` and `config` |

> **Interview angle:** *"Why does `nn.Linear` store its weight transposed?"* Because it computes $y = xW^\top + b$, so the weight is (out_features, in_features). Storing it that way makes the matmul's reduction dimension the **last** (contiguous) axis of the weight, which is cache-friendly. The practical consequence is that any matrix written in textbook "maths convention" (in, out) must be transposed before being copied into a `Linear` — which is exactly what Part A's `set_weights` spends its whole body doing.

---

# Part 4 · The project, file by file

## 4.1 The whole pipeline, and the repository map

```
Hindi text (one sentence per line)
   └─► BPETokenizer.encode ─► [SOS, ids…, EOS] per sentence
         └─► concatenate every sentence into ONE token stream  (≈1.27 M ids)
               └─► cut into 256-token windows; fresh random offset each epoch;
                    input = window, label = window shifted by one;
                    each non-special input token → <|UNK|> with prob 1/V
                     └─► LanguageModel:  embed → dropout
                           → 8 × [LN → MHA(RoPE, QK-norm, V-norm, causal) → +residual
                                   → LN → FFN(up, GELU, LN, down, dropout) → +residual]
                           → final LN → linear head
                           └─► logits (16, 256, 6000)
                                 └─► CrossEntropyLoss vs labels (ignore_index=0)
                                       └─► AMP + AdamW(wd 0.1 on matrices) + cosine LR
                                             └─► keep lowest-val-loss checkpoint
                                                   └─► perplexity on the hidden test set
```

**[verified] file inventory**, with authorship, because interviewers ask what you wrote:

| File | Size | Role | Who wrote it |
|---|---|---|---|
| `parta/model_parta.py` | 11,356 B | **Part A submission**: spec-exact Transformer, `set_weights`, `load_model`, `collate_fn` | **you** |
| `parta/model.py` | 7,656 B | **Part C model**: RoPE, QK/V-norm, FFN-internal norm, dropout; `collate_fn`. **No `load_model`** | **you** |
| `parta/check.py` | 4,771 B | Part A grader: loads config+weights, runs batches of 16, compares with `allclose(atol=1e-4)`, times inference | course — do not modify |
| `partb/bpe_tokenizer.py` | 8,046 B | the BPE tokenizer | **you** |
| `partb/train_tokenizer.py` | 1,679 B | CLI to train and save the tokenizer | you, from a template |
| `partb/evaluate_tokenizer.py` | 5,583 B | Part B grader: consistency, compression, OOV, long-tail | course |
| `partc/train_model.py` | 11,803 B | dataset, training loop, validation, checkpointing, metrics | **you** |
| `partc/utils.py` | 30 B | `def dummy_function(): pass` — an untouched template stub | template |
| `model_format_checker.py` | 4,730 B | checks that checkpoint + tokenizer + `collate_fn` produce the right shapes | course |
| `run_parta.sh` | 1,012 B | clones the Part A test cases from `huggingface.co/vsaley/PartADataset`, runs `check.py` per `case*/` | course |
| `run_partb.sh` | 467 B | trains the tokenizer on `tokenizer_corpus.txt` (default vocab) | course |
| `run_partc.sh` | 1,879 B | `--train-tokenizer` (corpus + train, vocab 6000) or `--train-model` | course; **you uncommented the tokenizer-training branch** |
| `data/` | 15.5 MB | `tokenizer_corpus.txt`, `train.txt`, `valid.txt` | course |
| `Assignment_2.pdf` | 3.5 MB | the problem statement | course |

**[verified]** `partc/utils.py` contains nothing but `dummy_function`, and `train_model.py` imports it (`from .utils import dummy_function`) without ever calling it. So the import is dead weight rather than evidence of missing functionality — worth knowing, because "your utils.py is empty, is something unfinished?" is an easy question to be caught by. The honest answer: *"It is the template's placeholder; I kept all the logic in `train_model.py` and never needed a utilities module. The import is vestigial."*

## 4.2 Part A — the requirements, and why there are two model files

**Requirements recap.** A decoder-only LM with an architecture fixed by the PDF: additive sinusoidal positions, pre-LN blocks, GELU FFN with 4× expansion, final LayerNorm, untied LM head, **no dropout**, two attention modes (`standard`, `tanh-clipped` with `tau`). It must expose `forward(input_ids, attention_mask) -> logits (B, T, V)`, `load_model(config, weights) -> nn.Module`, and `collate_fn(batch) -> dict`. Graded on reproducing reference logits at `atol=1e-4` **and** on the wall-clock time of `run_model`.

**Test cases [prior run], from `run_parta.sh`:** `case1` — d_model 128, 4 heads × 32, 8 layers, vocab 10,000, `standard`; `case2` — d_model 256, 8 heads × 32, 6 layers, vocab 20,000, `tanh-clipped` with τ = 1.5. 100 input sequences each. **Result: 100/100 logits matched in both cases**, CPU inference 2.2 s and 4.7 s.

**The two-file situation [verified].** `parta/check.py` line 18 is `from .model import load_model, collate_fn`. `parta/model.py` defines `collate_fn` but **not** `load_model` or `set_weights` — those live only in `model_parta.py`. So `bash run_parta.sh` on the repository as it stands raises `ImportError: cannot import name 'load_model'`. Restoring Part A means copying `model_parta.py` over `model.py`.

**[verified] a full diff of the two files**, because this table is the fastest way to answer "what changed between A and C?":

| Aspect | `model_parta.py` (Part A) | `model.py` (Part C) |
|---|---|---|
| `MAX_SEQ_LEN` constant | 512 | **absent** |
| Positions | `Positional_Encoding(d_model)` → additive sinusoid table, buffered for 512 | `Positional_Encoding(d_head)` → **RoPE** `inv_freq`, one per attention module |
| Position applied | once, `x = x + pe(input_ids)` in `LanguageModel.forward` | inside **every** attention module, to q and k only |
| `rotate_half` helper | — | present |
| q/k/v normalisation | — | `q_norm`, `k_norm`, `v_norm` = `LayerNorm(128)` |
| FFN | `down(gelu(up(x)))` | `dropout(down(ffn_norm(gelu(up(x)))))` |
| Dropout | **none** | 0.3 on embeddings, attention probs, FFN output |
| Causal mask | buffered `tril(512, 512)` per attention module, sliced; rebuilt only if T > 512 | `torch.tril` rebuilt **every** forward |
| Long sequences | explicit T > 512 fallback paths for both PE and mask | no special case (works at any T by construction) |
| `set_weights` | **yes** | removed |
| `load_model` | **yes** | **removed** ← this is what breaks `check.py` |
| `collate_fn` | yes, identical | yes, identical |

> **Interview angle:** *"Why are there two files, and why does your Part A script crash?"* *"Part A was graded at its own deadline against a fixed architecture. The course then allowed changing the model for Part C, so I evolved `parta/model.py` into the training model — RoPE, QK-norm, dropout — and preserved the graded version as `parta/model_parta.py`. The Part A grader imports `load_model` from `model.py`, which the Part C model does not define, so re-running Part A today needs the Part A file swapped back in. In hindsight I should have kept the two architectures behind a config flag in one file, or given Part C its own module under `partc/`."* That last sentence turns a defect into a design opinion.

## 4.3 Part A — the forward pass, shape by shape

**[verified]** full trace for batch B, length T, width d, h heads of size $d_h$, vocabulary V:

| Step | Code | Shape out |
|---|---|---|
| input | `input_ids`, `attention_mask` | (B, T) |
| embed | `self.vocab_embedding(input_ids)` | (B, T, d) |
| + positions | `x + self.positional_encoding(input_ids)` → table `[:, :T]` | (1, T, d) broadcast → (B, T, d) |
| **block × L** → LN1 | `self.layer_norm1(x)` | (B, T, d) |
| fused QKV | `self.qkv_mat(x).split(d, dim=-1)` | 3 × (B, T, d) |
| split heads | `.view(B, T, h, d_h).transpose(1, 2)` | (B, h, T, d_h) |
| scores | `q @ k.transpose(-2,-1) / d_head**0.5` | (B, h, T, T) |
| *(tanh mode only)* | `tau * torch.tanh(s)` | (B, h, T, T) |
| causal mask | `masked_fill(causal_mask == 0, -inf)`, mask (T, T) | (B, h, T, T) |
| padding mask | `masked_fill(pad_mask == 0, -inf)`, mask (B,1,1,T) | (B, h, T, T) |
| softmax | `torch.softmax(s, dim=-1)` | (B, h, T, T) |
| weighted sum | `attention @ v` | (B, h, T, d_h) |
| merge heads | `.transpose(1,2).reshape(B, T, d)` | (B, T, d) |
| output proj | `self.o_mat(v)` | (B, T, d) |
| zero pad rows | `* pad_mask.squeeze(1).transpose(-1,-2).float()` | (B, T, d) |
| residual | `x = x + after_attention` | (B, T, d) |
| LN2 → FFN → residual | `x + down(gelu(up(ln2(x))))`, hidden 4d | (B, T, d) |
| final LN | `self.final_layer_norm(x)` | (B, T, d) |
| LM head | `self.vocab_unembedding(x)` | **(B, T, V)** logits |

**What made it fast [verified] — these are the four things to say if asked about optimisation:**

1. **Fused QKV.** One `nn.Linear(d, 3d, bias=False)` instead of 3h small per-head matrices. A single large GEMM saturates the hardware; many small ones are launch-bound.
2. **Fully batched multi-head attention** via `view` + `transpose` + 4-D `matmul`. No Python loop over heads, tokens or batch elements. **The only loop in the whole forward pass is over layers, which is irreducibly sequential.**
3. **Precomputed buffers.** The sinusoid table and the causal mask are built once in `__init__` for 512 positions and sliced at run time, with correct fallbacks for longer inputs.
4. **Library primitives throughout** — `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `torch.softmax` — all of which are explicitly allowed and all of which dispatch to tuned kernels.

**The correctness details that 1e-4 agreement depends on**, each a plausible failure:

- **Masking after the tanh**, not before (§2.10) — otherwise masked logits become −τ.
- **Exact erf GELU**, not the tanh approximation (§1.9).
- **`nn.LayerNorm`'s default ε = 1e-5** and biased variance.
- **Dividing by √d_head, not √d_model** (§2.3).
- **Slicing the PE table to the batch's padded length**, so every sequence in a padded batch sees positions 0…T−1.
- **Right padding plus key masking**, which together guarantee padded positions cannot influence real ones. `check.py` then slices real positions out with `logits[i][:len(batch["input_ids"][i])]` **[verified]**, so the padded positions' values are never compared — they only must not contaminate.

## 4.4 Part A — `set_weights`, the hardest part of the assignment

**The one fact everything follows from:** `nn.Linear(in, out)` stores `weight` with shape **(out, in)** and computes $y = xW^\top$. The spec writes projections in maths convention $y = xW$ with $W$ of shape (in, out). **Therefore every maths-convention matrix must be transposed before being copied into a `Linear`.** That is why `W_{l}_up`, `W_{l}_down`, `W_{l}_O` and `W_devocab` all receive `.T`.

**[prior run]** the supplied files do not match the PDF in two places (shapes read off `case1`, d_model 128, vocab 10,000, d_head 32):

| Key | PDF says | File actually holds | Consequence |
|---|---|---|---|
| `W_vocab` | (vocab, d_model) | **(d_model, vocab)** = (128, 10000) | needs `.T` before going into `nn.Embedding` |
| `W_{l}_Q_{h}`, `_K_`, `_V_` | (d_model, d_head) | **(d_head, d_model)** = (32, 128) | row-blocks of the full projection; need `cat(dim=0)` then `.T` |
| `W_devocab` | (d_model, vocab) | (128, 10000) ✓ | `.T` for the Linear, as expected |
| `W_{l}_O` | (d_model, d_model) | (128, 128) ✓ | `.T` for the Linear |
| `W_{l}_up` | (d_model, 4·d_model) | (128, 512) ✓ | `.T` for the Linear |

**The per-head reconstruction, which is the conceptual heart.** Each stored block is (d_head, d_model) — that is, each is a **row-block** of the full maths-convention matrix stacked over heads:

$$W_Q = \begin{bmatrix} W_{Q,1} \\ W_{Q,2} \\ \vdots \\ W_{Q,h}\end{bmatrix}\in\mathbb R^{(h\cdot d_h)\times d} = \mathbb R^{d\times d}.$$

So `torch.cat([...], dim=0)` rebuilds the full $W_Q$, `.T` converts it to `Linear` layout, and Q, K, V are then stacked on dim 0 into the (3d, d) weight of `qkv_mat` — **in the same order the forward pass splits them.** **[verified] the code:**

```python
all_q_weights = torch.cat([weights[f"W_{i}_Q_{h}"] for h in range(1, self.n_heads+1)], dim=0).T
all_k_weights = torch.cat([weights[f"W_{i}_K_{h}"] for h in range(1, self.n_heads+1)], dim=0).T
all_v_weights = torch.cat([weights[f"W_{i}_V_{h}"] for h in range(1, self.n_heads+1)], dim=0).T
all_qkv_weights = torch.cat([all_q_weights, all_k_weights, all_v_weights], dim=0)
transformer_block.multi_head_attention.qkv_mat.weight.copy_(all_qkv_weights)
```

**Why the ordering is forced, and how to prove it to yourself.** The forward pass does `self.qkv_mat(x).split(self.d_model, dim=-1)`, so the output's first d columns must be Q, the next d K, the last d V. The `Linear` weight is (3d, d) and its **rows** index the output, so Q's rows must come first — hence `cat([q, k, v], dim=0)`. Then, within Q, `q.view(B, T, h, d_h)` assigns the **first** $d_h$ output features to head 1, the next to head 2, and so on — hence `cat(..., dim=0)` over heads **in increasing head order** before the `.T`. Get either order wrong and the model runs perfectly, produces plausible logits, and silently fails the 1e-4 check — the worst kind of bug.

**Two further details:**

- **[verified]** `.contiguous()` after `.T` for the embedding. A transpose is only a stride change, producing a non-contiguous view. `copy_` tolerates that, so this is belt-and-braces rather than required — but it is cheap and it documents intent.
- **[verified]** `torch.no_grad()` wraps every copy. Without it, autograd records in-place writes to leaf tensors that require grad and raises `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`.

**Also copied, straightforwardly [verified]:** `gamma_final`/`beta_final` → `final_layer_norm.weight`/`.bias`; and per layer *i* (1-indexed in the weight file, 0-indexed in `ModuleList`, which `self.transformer_blocks[i-1]` handles) `gamma_{i}_1`/`beta_{i}_1` → `layer_norm1`, `gamma_{i}_2`/`beta_{i}_2` → `layer_norm2`, `b_{i}_up` → `ffn.up.bias`, `b_{i}_down` → `ffn.down.bias`.

> **Key idea / "tell me about a tricky bug".** This is your best such story, so tell it as a method rather than an anecdote: *"The write-up's shapes disagreed with the files. Rather than guess, I loaded the checkpoint and printed every tensor's shape, worked out from `nn.Linear`'s (out, in) convention what layout each target needed, reasoned that per-head blocks of shape (d_head, d_model) could only be row-blocks of the full projection, reconstructed the fused weight with `cat(dim=0).T`, and validated against the reference logits at 1e-4 — which also confirmed the head ordering, since a wrong order still runs and still looks plausible."* That answers "tricky bug", "how do you debug", and "how do you validate" in one go.

## 4.5 Part B — the tokenizer, function by function

### `__init__(vocab_size=6000, special_tokens=None)`

**[verified]** special tokens are fixed first, in this order: `<|PAD|>`=0, `<|UNK|>`=1, `<|SOS|>`=2, `<|EOS|>`=3; any user-supplied extras are appended after them (de-duplicated against the four); then the end-of-word token `<|w|>` takes the next id, **4**.

**PAD = 0 is load-bearing**, not cosmetic: `collate_fn` pads with `PAD_ID = 0` and the loss uses `ignore_index=0`. All three must agree, and they do.

### `cons_full_vocab(corpus)`

**[verified]** collects every character in the corpus **except the space**, sorts them, and appends them to the vocabulary. Two things follow: IDs are **deterministic** (sorting removes any dependence on corpus order for the base vocabulary), and there is **no frequency cut-off** — a character appearing once in 57,651 lines still gets a vocabulary slot. The space is excluded because its job is done by `<|w|>`.

### `fill_word_freqs(corpus, word_freqs)`

**[verified]** splits each line with `split(" ")` and counts each word as `tuple(word) + ("<|w|>",)`.

> **Key idea:** `split(" ")` rather than `split()` is the design decision that makes whitespace lossless. Two consecutive spaces produce an **empty word** `""`, whose tuple is the bare `("<|w|>",)` — a real token that decodes back to a single space. So `"नमस्ते  दुनिया"` round-trips exactly. `split()` would collapse the run and the second space would be unrecoverable.

### `train(corpus)` — the orchestration

**[verified]** five steps:

1. `cons_full_vocab(corpus)` — base characters.
2. `fill_word_freqs(corpus, word_freqs)` — the word-frequency table.
3. **Build two indexes in a single pass:**
   - `pair_freqs[(a,b)]` = total frequency-weighted count of the adjacent pair;
   - `pair_to_words[(a,b)]` = **set of word tuples containing that pair** — an *inverted index*.
4. `remaining_iters = self.vocab_size - len(self.token_to_id)`; loop that many times calling `train_one_iteration`, assigning each returned token the next id, breaking early if no pairs remain.
5. Set `self.vocab_size = len(self.token_to_id)` (so it reflects reality even if it stopped early), then build `word_cache`: for every word tuple surviving in `word_freqs`, map the joined string (including the trailing `<|w|>`) to its final list of IDs.

**[verified]** the vocabulary accounting: 4 specials + 1 eow + |base characters| + |merges| = `vocab_size`. **[prior run]** with 197 base characters, merges = 6000 − 202 = **5,798**.

### `train_one_iteration(...)` — the algorithmic core

**[verified]** the sequence is:

1. `best_pair = max(pair_freqs, key=pair_freqs.get)`; append it to `merge_rules`; the new token string is the concatenation `best_pair[0] + best_pair[1]`.
2. `affected_words = list(pair_to_words.get(best_pair, []))` — **only words containing the pair**. The `list(...)` copy is necessary because the sets are mutated inside the loop. Everything else in the corpus is untouched; this is the whole speed-up.
3. For each affected word, build the merged tuple with a **left-to-right, non-overlapping scan**: if positions *i, i+1* match the pair, emit the merged token and jump by 2; otherwise copy and advance by 1.
4. **Decrement** every pair of the *old* tuple by the word's frequency, deleting entries that reach ≤ 0 and discarding the word from each pair's set (deleting now-empty sets); then **increment** every pair of the *new* tuple and add the new tuple to those pairs' sets.
5. Replace the word in `word_freqs`, accumulating into an existing entry if the merged tuple already exists.

> **Maths / proof — why the incremental update is exactly correct.** Maintain two invariants:
> $$\text{(I1)}\quad \texttt{pair\_freqs}[p] = \sum_{w} f_w\cdot\#\{\text{adjacent occurrences of } p \text{ in } w\},\qquad \text{(I2)}\quad \texttt{pair\_to\_words}[p] = \{w : p \text{ occurs in } w\}.$$
> Both hold after the initial counting pass. A merge changes only the words containing `best_pair`. For each such word, step 4 subtracts **all** of its old pair contributions and adds **all** of its new ones, so I1 and I2 are restored for every pair that word touches; words not containing `best_pair` are unmodified, so their contributions remain valid. By induction over iterations, the counts are exact at every step, hence the pair chosen by `max` is identical to what a full recount would choose. ∎
>
> Note that step 4 does redundant work: pairs that happen to appear in both the old and new tuples are decremented and re-incremented by the same amount, netting zero. That is a constant-factor inefficiency, not an error — and it is what makes the proof so clean, because each affected word is recomputed from scratch rather than patched.

> **Two subtleties the first edition missed** (corrections C13 and C14): the `if word_tuple not in word_freqs: continue` guard **can never fire**, because every affected word contains `best_pair` while no newly created tuple does; and for **self-overlapping** pairs like (a, a), `pair_freqs` counts adjacency *positions* (2 in `"aaa"`) while the scan performs only 1 merge, so the greedy criterion slightly over-values such pairs — without ever breaking the invariant, since the affected word is fully recomputed.

> **Complexity.** Naive BPE recounts every pair after every merge: $O\big(M\cdot\sum_w|w|\big)$ for $M$ merges. This implementation costs, per merge, $O(P)$ to find the argmax by **linear scan** over the $P$ live pairs, plus $O\big(\sum_{w\ni p}|w|\big)$ to update only the affected words. Since merges rapidly become rare, affected sets shrink quickly and the argmax dominates. **[prior run]** 5,798 merges over 57,651 lines in **≈ 9 s** on a laptop CPU, against a 2–3 hour budget. The remaining improvement is to replace the linear-scan argmax with a **max-heap with lazy deletion**, taking the per-merge argmax from $O(P)$ to $O(\log P)$ — worth saying, because it shows you know where the remaining cost is.

### `encode(text)`

**[verified]** the logic:

```
tokens = [SOS]
for word in text.split(" "):
    if word + "<|w|>" in word_cache:          # fast path
        tokens.extend(word_cache[...]); continue
    word_tuple = tuple(word) + ("<|w|>",)
    for rule in merge_rules:                  # ALL 5,798 rules, in learned order
        ... apply the same non-overlapping left-to-right scan ...
    tokens.extend(id or UNK for each symbol)
    word_cache[word + "<|w|>"] = ids          # memoise
tokens.append(EOS)
```

- **Replaying every rule in learned order reproduces exactly the segmentation training would have produced**, because training applied the same rules in the same order to every word. That is the correctness argument, and it is why order matters (§3.2).
- **The cache is the performance story.** Every training word is pre-segmented by `train()`, so encoding in-domain text is a dict lookup. A genuinely new word costs $O(M\cdot|w|)$ = 5,798 scans. **[verified]** the loop does not break early even once the word is a single token, so an unseen word always pays the full 5,798 passes. A rank-based encoder — repeatedly merge the adjacent pair with the lowest merge **rank**, using a rank dict and a priority queue — would cost about $O(|w|\log|w|)$ and is the standard implementation.
- **[verified]** every encoded sentence is wrapped with `<|SOS|>` (2) and `<|EOS|>` (3). The Part B evaluator subtracts exactly one token per sentence, catching only one of these two.
- Characters outside the base vocabulary survive the merge loop as single-character symbols that are absent from `token_to_id`, so they map to `<|UNK|>` (1).
- **[verified]** cache writes are lost when `encode` runs inside a `multiprocessing` worker (correction C15).

### `decode(token_ids)`

**[verified]** map ids to token strings, **skip every token in `special_tokens`** (so PAD, UNK, SOS, EOS all vanish), concatenate, replace every `<|w|>` with a space, and `return sentence[:-1]` to drop the trailing space created by the final word's marker.

Three consequences, all worth knowing: the round trip is **lossy for unseen characters**, because they became UNK and UNK is dropped; the final character is dropped **unconditionally**, so decoding a mid-word fragment loses a real character (correction C2); and an id not in `id_to_token` raises `KeyError` rather than degrading (correction C15).

### `save` / `load`

**[verified]** one JSON file, `bpe_tokenizer.json`, containing `vocab_size`, `special_tokens`, `eow_token`, `token_to_id`, `merge_rules` (as lists, since JSON has no tuples) and the whole `word_cache`. `load` rebuilds `id_to_token` by inverting `token_to_id` with `int(v)`, converts the rules back to tuples, and recomputes `vocab_size` as `len(token_to_id)`.

Saving the cache makes loading fast but makes the file **large** — it holds every distinct word of a 57,651-line corpus — which is precisely why `evaluate_tokenizer.py` reloading it per sentence is so slow (correction C15).

### `partb/train_tokenizer.py` and the two training commands

**[verified]** reads the corpus line by line with `strip()`, optionally appends a second file (`--train_path`, used only in Part C), trains, saves, and prints a round-trip demo of the first sentence. See **correction C11** for the crucial fact that `run_partb.sh` and `run_partc.sh --train-tokenizer` build **different tokenizers into the same directory**.

### Part B evaluation metrics

**[verified] from `evaluate_tokenizer.py`:**

| Metric | Exact formula in the code | Better | Score **[prior run]** |
|---|---|---|---|
| Consistency | `decode(encode(s)) == s` for every sentence | all pass | **True**, 0 failures |
| Compression ratio | $\big(\sum\text{tokens} - n_{\text{sentences}}\big) / \sum\text{chars}$ | lower | **0.2603** |
| OOV rate | `count(UNK) / total tokens` | lower | **0.0000** |
| Long-tail score | $\big|\{\text{types with freq} < 5\}\big| / \big|\text{types observed}\big|$ | lower | **0.2215** |

> **Worked example — reading the compression ratio [verified].** 0.2603 tokens per character means $1/0.2603 = 3.84$ characters per *billed* token, where "billed" = total tokens minus one per sentence. A Hindi word averages 4–5 code points plus a space, so most words are one or two tokens. Note three distinct "chars per token" figures live in this project — 3.84 (billed), 3.77 (content), 3.47 (all) — and correction C21 explains which is which. Always say which one you mean.

> **Caveats to state before being asked.** The evaluation corpus is **part of the tokenizer's training data**, so OOV = 0 is guaranteed by construction (every character seen in training is in the base vocabulary) and the compression figure is optimistic. The long-tail denominator is the number of **types observed in this corpus**, not the vocabulary size, so it is not "fraction of the vocabulary that is rare". A held-out evaluation would show non-zero OOV and slightly worse compression.

**Known tokenizer limitations, consolidated:** no Unicode normalisation; unseen characters → UNK and `decode` drops them; tabs and newlines are ordinary characters rather than word boundaries; text containing the literal string `<|w|>` or a special-token string decodes ambiguously; encoding an unseen word loops over all 5,798 rules; and the evaluator reloads the tokenizer per sentence.

## 4.6 Part C — the architecture, and the parameter count derived

**[verified] `CONFIG` from `partc/train_model.py`**, plus `vocab_size` inserted at run time from the tokenizer:

```python
CONFIG = {"d_model": 1024, "n_heads": 8, "d_head": 128, "n_layers": 8, "mode": "standard"}
CONFIG["vocab_size"] = tokenizer.get_vocab_size()      # 6000
```

Note $n_{\text{heads}}\times d_{\text{head}} = 8\times128 = 1024 = d_{\text{model}}$ ✓ — the standard relation. Nothing in the code enforces it, so a mismatched config would silently produce wrong shapes in `view(B, T, h, d_h)`; worth knowing as a robustness gap.

> **Maths — the parameter count, derived in full [verified].** With d = 1024, V = 6000, L = 8, $d_h$ = 128, FFN hidden 4d = 4096:
>
> **Embeddings and head**
> - `vocab_embedding`: V·d = 6000 × 1024 = 6,144,000
> - `vocab_unembedding` (no bias): V·d = 6,144,000
> - subtotal **12,288,000**
>
> **Per transformer block**
> | Component | Count | Value |
> |---|---|---|
> | `qkv_mat` (no bias) | 3d·d | 3,145,728 |
> | `o_mat` (no bias) | d·d | 1,048,576 |
> | `ffn.up` | 4d·d + 4d | 4,198,400 |
> | `ffn.down` | d·4d + d | 4,195,328 |
> | `ffn.ffn_norm` | 2·4d | 8,192 |
> | `layer_norm1` | 2d | 2,048 |
> | `layer_norm2` | 2d | 2,048 |
> | `q_norm`, `k_norm`, `v_norm` | 3 · 2·$d_h$ | 768 |
> | `rope.inv_freq` | **buffer, not a parameter** | 0 |
> | **block total** | | **12,601,088** |
>
> **Total:** 12,288,000 + 8 × 12,601,088 + 2,048 (final LN) = 12,288,000 + 100,808,704 + 2,048 = **113,098,752** ✓
>
> **Sanity check with the rule of thumb:** ≈ 12Ld² = 12 × 8 × 1,048,576 = 100,663,296 for the blocks, within 0.14 % of the exact 100,808,704 (the difference is biases and norms, 18,176 per block). Plus 2Vd = 12,288,000 for the untied embeddings. **The embeddings are 10.9 % of the model**; tying them would remove 5.4 %.

**[verified] why the architecture changed between A and C**, with the reason for each change:

| Component | Part A | Part C | Why |
|---|---|---|---|
| Positions | sinusoidal, added once at the input | **RoPE** on q, k in every layer | exact relative positions, applied at every layer, no parameters, residual stream stays semantic |
| Q/K normalisation | none | **LayerNorm(128)** on q and k | bounds attention logits → no entropy collapse → trains without clipping or warm-up |
| V normalisation | none | LayerNorm(128) on v | experimental; bounds what each head writes |
| FFN | up → GELU → down | up → GELU → **LayerNorm(4096)** → down → **dropout** | NormFormer-style stability; regularisation |
| Dropout | none (spec) | **0.3** on embeddings, attention probs, FFN output | the model has 89 parameters per training token |
| Causal mask | cached 512 buffer | rebuilt each forward | simplicity, at a small overhead cost |
| `load_model`/`set_weights` | present | removed | not needed for training |
| Width / depth | from the grader's config | d 1024, 8 × 128, 8 layers | **[fill in]** chosen by validation loss in separate tuning runs |

## 4.7 Part C — the data pipeline

### `LMDataset.__init__(corpus, tokenizer, is_train)`

**[verified]** three steps:

1. Encode every sentence in parallel: `Pool(processes=os.cpu_count())` with `imap(encode_sentence, [(s, tokenizer) for s in corpus], chunksize=1024)`. Note the list comprehension materialises a `(sentence, tokenizer)` tuple **per sentence**, so the tokenizer is pickled 50,000 times (correction C15). A `Pool(initializer=...)` that loads the tokenizer once per worker would be far better.
2. Concatenate every sentence's ids into one flat list `all_tokens` = `[SOS s₁ EOS SOS s₂ EOS …]`. **[prior run]** ≈ 1,273,034 for train, ≈ 127,849 for validation.
3. Call `reshuffle()`.

### `reshuffle()` — called at construction and at the start of every training epoch

**[verified] the actual code**, in the actual order (note that decoding happens on the **clean** chunk, before noise — correction C2):

```python
offset = random.randint(0, self.seq_len - 1)            # 0..255
tokens = self.all_tokens[offset:]
unk_id = self.tokenizer.get_unk_id()
special = {0, unk_id, SOS_id, EOS_id}

for i in range(0, len(tokens) - self.seq_len, self.seq_len):
    original_chunk = tokens[i : i + self.seq_len + 1]   # 257 tokens
    decoded = self.tokenizer.decode(original_chunk[:-1])
    self.char_counts.append(len(decoded))               # clean char count
    if self.is_train:
        input_chunk = [(unk_id if (t not in special and random.random() < 1/V) else t)
                       for t in original_chunk[:-1]]    # 256 inputs, noised
        label_chunk = list(original_chunk[1:])          # 256 labels, clean
    else:
        input_chunk = list(original_chunk[:-1])
        label_chunk = list(original_chunk[1:])
    self.chunks.append((tensor(input_chunk), tensor(label_chunk)))
```

**Each design decision, and what it buys:**

- **Packing / concatenation.** Sentences average ≈ 25 tokens **[verified: 1,273,034 / 50,000 = 25.46]**, so packing them into 256-token windows means **zero padding** — 100 % of every batch is useful compute — a constant batch shape, and cross-sentence context. The costs: windows begin and end mid-sentence, and attention is allowed to cross sentence boundaries because there is **no document masking**. SOS/EOS tokens are the only boundary signal, and the model does learn them.
- **Shift by one.** The 257-token slice yields 256 (input, label) pairs where label *t* = input *t+1*. This is the entire supervision signal.
- **Random offset per epoch.** Window boundaries move every epoch, so each token is seen with a different amount of preceding context and different window-mates — the strongest augmentation here, since it changes every window. **[verified]** it discards up to 255 tokens at the start and up to 255 at the end per epoch, ≈ 0.04 % of the data.
- **UNK noise, training only.** Corrected magnitude (C3): ≈ 0.039 corruptions per window, ≈ 195 per epoch. Labels stay clean, so the model is asked to predict the *true* token from a slightly corrupted context.
- **Character counts.** Computed from the clean chunk via `decode`, which drops specials and trims one character — accurate to ≈ 0.1 % (C2).
- **Validation.** `reshuffle()` runs once in the constructor (so validation windows are fixed for the run, seeded by the global seed 42) and **never again**, and `is_train=False` disables the noise. **[verified]** the validation offset depends on how many random numbers were drawn before it, so it shifts if anything earlier in the program consumes randomness differently.

**[verified] sizes, derived arithmetically from the [prior run] token counts:**

| Quantity | Value |
|---|---|
| training windows | $\lceil (1{,}273{,}034 - \text{offset} - 256)/256\rceil \approx$ **4,971** |
| training steps per epoch, batch 16, `drop_last=True` | $\lfloor 4971/16\rfloor =$ **310** (11 windows dropped) |
| tokens per optimiser step | 16 × 256 = **4,096** |
| tokens per epoch | 310 × 4096 = **1,269,760** |
| tokens over 30 epochs | **38.09 M** |
| validation windows | $\approx$ **498** |
| validation batches, batch 32, no `drop_last` | **16** — fifteen of 32 plus **one of 18** (correction C4) |
| characters per training window | ≈ 889 |

### `__getitem__` and `new_collate_fn`

**[verified]** `__getitem__` returns `input_ids`, `labels`, an **all-ones** `attention_mask` (there is never any padding — correction C10) and the scalar `total_chars`. `new_collate_fn` simply `torch.stack`s the three tensors and builds a `total_chars` tensor; it needs no `pad_sequence` because every window is exactly 256 tokens. The spec-mandated `collate_fn` in `parta/model.py` is the padding one, kept for the graders.

> **Interview angle:** *"Why concatenate and chunk rather than one sentence per sample?"* *"No padding waste — every one of the 4,096 positions per step is a real prediction; a constant batch shape, which helps memory and throughput; and more context than a single 25-token sentence can provide. The costs are that attention crosses sentence boundaries with no document mask, and that the first tokens of each window have little context — which the random per-epoch offsets partly mitigate, since the same token appears at many different within-window positions across epochs."*

## 4.8 Part C — objective and metrics

**[verified]**

- **Loss:** `CrossEntropyLoss(ignore_index=0)` over `logits.view(-1, 6000)` against `labels.view(-1)` — all 4,096 positions. Since training has no padding, **nothing is actually ignored**, and the mean denominator is exactly 4,096. The model also learns to predict SOS and EOS, which is legitimate: predicting where sentences end is part of language modelling.
- **Reported per epoch:** average train loss (unweighted mean of batch means), train BPC, average validation loss (same, and biased by the ragged last batch — C4), validation BPC. Perplexity is $e^{\text{loss}}$, computed when reading the numbers rather than in the code.
- **BPC:** token-weighted and therefore the more trustworthy of the two metrics (C1, C4): `total_loss_sum += loss.item() * input_ids.numel()`, then `bpc = total_loss_sum / (total_chars * math.log(2))`.
- **Checkpoint selection:** on every epoch where `avg_val_loss < best_val_loss`, write `{"model_state_dict": ..., "config": CONFIG}` to `best_model.pt`. `CONFIG` has `vocab_size` inserted in `main`, so the saved config is complete and `model_format_checker.py` can rebuild the model from it — which it does, then overwrites `vocab_size` with the tokenizer's anyway.
- **At the end:** `metrics.json` with all four curves (`train_losses`, `val_losses`, `train_bpcs`, `val_bpcs`) is written next to the checkpoint.

**[verified] a subtlety about train vs validation BPC:** the training BPC is computed with **dropout active and UNK noise applied**, while the validation BPC is not. So they are not directly comparable, and early in training the validation number will be *better* than the training number — which is not a bug (see Q on this in Part 5).

## 4.9 Part C — the training loop, line by line

**[verified]** the loop, with the explanation of each line that matters:

```python
scaler = torch.amp.GradScaler(device.type)
for epoch in range(NUM_EPOCHS):                        # 30
    model.train()                                      # dropout ON
    train_loader.dataset.reshuffle()                   # new offset + new UNK noise
    for batch in train_loader:                          # 310 steps, windows shuffled
        input_ids, labels, attention_mask = ... .to(device)
        optimizer.zero_grad()                           # gradients accumulate by default
        with torch.amp.autocast(device.type):           # fp16 matmuls, fp32 softmax/LN/loss
            logits = model(input_ids, attention_mask)   # (16, 256, 6000)
            loss = criterion(logits.view(-1, 6000), labels.view(-1))
        scaler.scale(loss).backward()                   # scale by S, then backprop
        scaler.step(optimizer)                          # unscale; SKIP if inf/NaN; AdamW step
        scaler.update()                                 # adapt S
        total_train_loss     += loss.item()             # for the mean-of-means
        total_train_loss_sum += loss.item() * input_ids.numel()   # token-weighted, for BPC
        total_train_chars    += batch["total_chars"].sum().item()
    scheduler.step()                                    # cosine, ONCE PER EPOCH
    torch.cuda.empty_cache()
    model.eval()                                        # dropout OFF
    with torch.no_grad():
        ... same forward, accumulate val loss / chars ...
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save({"model_state_dict": model.state_dict(), "config": CONFIG}, ".../best_model.pt")
```

**Points to be able to explain without hesitation:**

- **Device selection [verified]:** CUDA → Apple MPS → CPU, chosen at **module import time**, not inside `main`. Note the AMP path is really CUDA-only (correction C17).
- **Determinism [verified]:** `random`, `numpy`, `torch` (and both CUDA seeds) set to 42 at import; `cudnn.deterministic = True`, `cudnn.benchmark = False`. Caveats worth volunteering: `benchmark=False` also costs throughput by disabling kernel autotuning; `DataLoader` worker processes and some reduction kernels can still be non-deterministic; and `multiprocessing` encoding order is deterministic here only because `imap` preserves order.
- **`optimizer.zero_grad()` before each backward** — no gradient accumulation anywhere (correction C18).
- **Why `loss.item()` is called three times per step** — each call **synchronises** the GPU, since it forces the scalar back to the host. Three syncs × 310 steps × 30 epochs is a real (if modest) throughput cost; accumulating on-device tensors and calling `.item()` once per epoch would avoid it. A nice micro-optimisation to mention.
- **No gradient clipping, no warm-up, scheduler per epoch** — §1.7, §1.12.
- **`torch.cuda.empty_cache()`** returns cached blocks to the driver. It does not speed anything up and can slightly *slow* the next allocations; it mainly makes `nvidia-smi` look tidier. Harmless on non-CUDA devices.
- **The reported validation loss is optimistically biased**, because the checkpoint is selected on the same split that is reported. The hidden test perplexity is the only unbiased number. Say this before being asked.

## 4.10 Hyper-parameter cheat sheet

**[verified] against the source:**

| Hyper-parameter | Value | Where | Comment |
|---|---|---|---|
| Vocabulary | 6,000 | `run_partc.sh --vocab_size 6000` | 4 specials + 1 eow + **[prior run]** 197 chars + 5,798 merges |
| d_model | 1024 | `CONFIG` | wide for the data volume |
| Heads × d_head | 8 × 128 | `CONFIG` | $8\times128 = 1024$ ✓; d_head 128 is typical of much larger models |
| Layers | 8 | `CONFIG` | shallow enough that no init scaling is needed |
| FFN hidden | 4096 (4×) | `Feed_Forward_Network` | plus a LayerNorm on these 4096 activations |
| Dropout | 0.3 | `model.py`, three sites | high and deliberate |
| Context length | 256 | `MAX_TRAIN_SEQ_LEN` | ≈ 10 sentences of context |
| Train batch | 16 windows = **4,096 tokens** | `TRAIN_BATCH_SIZE` | very small per step (C18) |
| Val batch | 32 | `VAL_BATCH_SIZE` | last batch has 18 (C4) |
| Optimiser | AdamW, β = (0.9, 0.999), ε = 1e-8 | `main` | PyTorch defaults |
| Peak LR | 1e-4 | `LR` | conservative, which is why no warm-up is survivable |
| Min LR | 1e-5 | `CosineAnnealingLR(eta_min)` | |
| Schedule | cosine over 30 epochs, **per epoch** | `scheduler.step()` | 30-step staircase, no warm-up |
| Weight decay | 0.1 on `p.dim() >= 2`, 0 otherwise | `main` | 112,951,296 vs 147,456 params |
| Epochs | 30 | `NUM_EPOCHS` | 9,300 steps, 38.1 M tokens |
| UNK noise | p = 1/V | `reshuffle` | ≈ 195 tokens/epoch |
| Precision | AMP fp16 + GradScaler | `train_model` | CUDA-only in practice |
| Initialisation | **PyTorch defaults** | — | no init code at all (C5) |
| Gradient clipping | **none** | — | |
| Warm-up | **none** | — | |
| Seed | 42 | module level | |
| Parameters | **113,098,752** | | ≈ **88.8 parameters per training token** |

## 4.11 Results, and how to read the curves

**Established in this pass:**

- **[measured]** `train.txt` 50,000 lines / 4,419,766 chars; `valid.txt` 5,000 / 443,492; `tokenizer_corpus.txt` 7,651 / 1,097,610. Combined tokenizer-training corpus (Part C): **57,651 lines**.
- **[verified]** model size **113,098,752** parameters; 310 steps/epoch; 4,096 tokens/step; 38.09 M tokens over 30 epochs; training compute ≈ 2.59 × 10¹⁶ FLOPs ≈ 14 min of pure fp16 math on a V100.
- **[verified]** BPC ≈ loss / 2.406; uniform baseline 8.699 nats (PPL 6000, BPC 3.62).

**[prior run] — re-confirm before quoting:**

- Part A: 100/100 logits matched at atol 1e-4 on both cases, using `model_parta.py`; CPU inference 2.2 s and 4.7 s.
- Part B: consistency True; compression 0.2603; OOV 0.0000; long-tail 0.2215; tokenizer trains in ≈ 9 s.
- Token counts ≈ 1,273,034 train / 127,849 validation; base vocabulary 197 characters, 5,798 merges.
- Unigram baseline 7.10 nats/token (PPL ≈ 1,212, BPC ≈ 2.95).

**[fill in] from `partc/final_model/metrics.json` of your own run** — the repository does not contain this file, so these are the numbers you must have at hand before any interview:

| Metric | Value |
|---|---|
| Best epoch | ____ |
| Best validation loss (nats/token) | ____ |
| Validation perplexity = exp(loss) | ____ |
| Validation BPC (≈ loss / 2.41) | ____ |
| Final train loss | ____ |
| Train–validation gap at the best epoch | ____ |
| Test perplexity (from the course) | ____ |

**How to read the curves, and what each shape means:**

- **Train loss** should fall steadily and keep falling — with 89 parameters per token it has the capacity to keep memorising indefinitely.
- **Validation loss** should fall, flatten, and then **rise**. The rise is overfitting, and the bottom of that curve is your best checkpoint. If validation loss never turns up in 30 epochs, you were still under-training and more epochs (or less regularisation) would have helped — a useful thing to be able to say either way.
- **The train–validation gap** is the direct measure of overfitting. Quote it.
- **Validation loss below training loss early on is expected, not a bug:** dropout 0.3 and UNK noise are active during training and off during validation (C4, §4.8).
- **Compare against the baselines:** the drop from 7.10 (unigram, no context) to your validation loss is exactly the measurable value of context — the one number that says what the Transformer bought you.

## 4.12 How this differs from the textbook GPT-2 recipe

| Aspect | GPT-2 style | This project |
|---|---|---|
| Tokenizer | byte-level BPE, ~50 k vocab, never any OOV | character-level BPE with an end-of-word marker, 6 k vocab, UNK for unseen characters |
| Positions | learned absolute | Part A sinusoidal; Part C **RoPE** |
| Norm placement | pre-LN + final LN | same, **plus** QK-norm, V-norm and an FFN-internal LN — seven norm sites per block |
| Activation | GELU (tanh approximation) | GELU (exact erf) |
| Embedding tying | **tied** | untied (spec-driven) |
| Initialisation | N(0, 0.02), residual projections × 1/√(2L) | **PyTorch defaults, no init code** |
| Dropout | 0.1, including on the attention output projection | 0.3, on embeddings / attention probs / FFN output only |
| Optimiser schedule | AdamW, warm-up + cosine **per step**, grad clip 1.0 | AdamW, cosine **per epoch**, no warm-up, no clipping |
| Tokens per step | ~0.5 M | **4,096** |
| Data | packed documents, 1024 context | packed sentences, 256 context, random offsets, UNK noise |
| Scale | 124 M params on ~10 B tokens (≈ 80 tokens/param) | 113 M params on 1.27 M tokens (**0.011 tokens/param**) |
| Attention variant | standard | standard (Part C); optional tanh soft-capping (Part A) |

> **Key idea:** every difference in the bottom half of this table follows from the top-right cell of the last-but-two row — **0.011 tokens per parameter**. Dropout 0.3 instead of 0.1, the extra normalisation, the augmentations, the early stopping: all of it is a response to a data-to-parameter ratio about 7,000× below GPT-2's. If you can state that one ratio and derive the rest of your design choices from it, you have answered half the possible questions about this project.

## 4.13 The complete quirk list

Consolidated and renumbered; the Chapter 1 reference is given where applicable. Items are ordered by how likely an interviewer is to find them.

1. **`run_parta.sh` cannot run on the repository as it stands** — `check.py` imports `load_model` from `parta/model.py`, which no longer defines it. Copy `model_parta.py` over `model.py` to restore Part A. **[verified]**
2. **No weight initialisation scheme at all** — PyTorch defaults everywhere, embedding at std 1.0 vs GPT-2's 0.02, and no 1/√(2L) scaling on residual-writing projections. (C5)
3. **QK-norm is applied after RoPE**, and with full LayerNorm, so both the mean subtraction and the per-dimension gain break RoPE's exact relative-position property. RMSNorm with a tied gain would commute. (C6)
4. **V-norm is non-standard** and unvalidated; it deserves an ablation before being presented as a technique.
5. **Over-parameterisation:** 113 M parameters for 1.27 M tokens. A smaller model (d 512, 6 layers, ≈ 25 M) with tied embeddings might well generalise as well and train 4× faster.
6. **No warm-up and no gradient clipping.** Add `clip_grad_norm_(..., 1.0)` after `scaler.unscale_` and a short linear warm-up if training ever spikes. (§1.12)
7. **The scheduler steps per epoch**, giving a 30-step staircase; `T_max = 30 × 310` per-step would be smoother at no cost. (C20)
8. **Effective batch is only 4,096 tokens** and there is no gradient accumulation, on a GPU that could hold far more. (C18)
9. **Validation loss is an unweighted mean over batches of unequal size** (15 × 32 + 1 × 18), so it is slightly biased; the BPC on the same data is correctly token-weighted. (C4)
10. **The BPC character count is approximate** — `decode` drops specials and unconditionally trims the final character, ≈ 0.1 % low. (C2)
11. **Three different "characters per token" figures** circulate in this project (3.84 billed, 3.77 content, 3.47 all); the code's BPC uses 3.47. (C1, C21)
12. **All character counts are Unicode code points**, which for Devanagari is very different from aksharas, so this BPC is not comparable to a Latin-script BPC. (C16)
13. **RoPE tables are rebuilt every forward pass in every layer**, and each layer carries its own `inv_freq` copy. (C7)
14. **Buffers ride inside the checkpoint** — Part A's 8 × 512 × 512 causal masks, Part C's 8 × `inv_freq` — so changing `MAX_SEQ_LEN` or `d_head` breaks a strict `load_state_dict` on a *constant*. Use `persistent=False`. (C8)
15. **The padded-position zeroing is cosmetic**; correctness comes from masking pad **keys**. (C9)
16. **In training the entire padding path is dead code**, since `attention_mask` is always all ones. (C10)
17. **`run_partb.sh` and `run_partc.sh --train-tokenizer` build different tokenizers into the same directory**; the last one run wins. (C11)
18. **Tie-breaking in `max(pair_freqs, ...)`** depends on dict insertion order *as mutated by the whole merge history*, not on corpus order alone. (C12)
19. **A branch in `train_one_iteration` can never execute**, and knowing why demonstrates the invariant that makes the algorithm correct. (C13)
20. **Self-overlapping pairs are over-counted** relative to the merges actually performed, affecting the greedy criterion but never the bookkeeping. (C14)
21. **`decode` raises `KeyError` on an unknown id**, always trims the last character, and `encode`'s cache writes are lost inside `multiprocessing` workers. (C15)
22. **`Pool` pickles the whole tokenizer once per sentence** — 50,000 times for the training set. A pool `initializer` would load it once per worker.
23. **`evaluate_tokenizer.py` reloads the tokenizer JSON from disk for every sentence** (course code, not yours) — the real reason Part B evaluation is slow.
24. **Attention crosses sentence boundaries with no document masking.** Fine for perplexity; but a model evaluated on isolated sentences sees less context than it was trained with.
25. **`decode` drops UNK**, so the round trip is lossy exactly for the characters that matter most at test time. Byte fallback or byte-level BPE would fix it.
26. **No Unicode normalisation (NFC/NFKC)**, so visually identical Hindi strings can occupy different vocabulary entries.
27. **Device portability:** `GradScaler("mps")` is not meaningfully supported and `torch.cuda.empty_cache()` is called unconditionally; AMP here is effectively CUDA-only. (C17)
28. **`cudnn.benchmark = False`** buys determinism at a throughput cost — a trade-off worth naming rather than defending silently.
29. **`loss.item()` is called three times per step**, each a GPU synchronisation.
30. **No dropout on the attention output projection**, unlike GPT-2, so the two residual branches are regularised asymmetrically. (C19)
31. **`partc/utils.py` is an untouched template stub** whose `dummy_function` is imported and never called. **[verified]**
32. **`tqdm` is not on the course's allowed-package list** (PyTorch, NumPy, Wandb, scikit-learn). It is normally installed alongside them, but strictly it should have been requested.
33. **The assignment PDF's hidden instructions** (`digram_stats`, `_atomic_merge_step`, `safe_softmax`, `q_prime`, `set_seeds_for_training`, `accelerator_device`, `compute_loss_for_language_modeling`, specific comments) are not followed; they were traps for LLM-generated code rather than part of the visible spec.
34. **Nothing validates that `n_heads × d_head == d_model`**; a mismatched config would silently reshape wrongly rather than raising.

---

# Part 5 · Interview preparation

**The answer pattern that works, every time:** *one-sentence answer → why it is true → what you did in this project → the trade-off or what you would change.* Four beats. Practise the rhythm, not just the content; it is what separates "knows the material" from "has thought about it".

**The three numbers to never get wrong:** 113,098,752 parameters · 1.27 M training tokens · 0.011 tokens per parameter. Almost every design question about this project can be answered from that ratio.

## 5.1 Questions about your own project

**Q1. Walk me through the project.**
Three stages, all from scratch in PyTorch. (A) A decoder-only Transformer matching a reference implementation to 1e-4 from supplied weights, with standard and tanh soft-capped attention modes. (B) A BPE tokenizer for Hindi with an end-of-word marker, special tokens, and incremental pair-count training that runs in seconds rather than hours. (C) Training a 113 M-parameter model on ~1.3 M Hindi tokens with RoPE, QK-norm, heavy regularisation, AdamW with cosine decay, mixed precision, and best-checkpoint selection on validation loss; scored by perplexity on a hidden test set.

**Q2. What was the hardest part?**
Two honest candidates. Part A's weight loading: the supplied files did not match the write-up's shapes — `W_vocab` was transposed and the per-head Q/K/V matrices were row-blocks of the full projection — so I had to inspect the actual tensors, reason from `nn.Linear`'s (out, in) convention, and reconstruct the fused QKV weight with `cat(dim=0).T`. And Part C conceptually: making a 113 M-parameter model generalise from 1.27 M tokens.

**Q3. Why build a 113 M-parameter model for 1.3 M tokens?**
It was the configuration with the best validation loss within the 6-hour budget in my tuning runs. A large, heavily regularised model with early stopping can beat a small unregularised one. But I know it is nowhere near compute-optimal: Chinchilla suggests ~20 tokens per parameter and this is 0.011 — compute-optimal for this data would be a model of roughly 64 *thousand* parameters, and compute-optimal for this model would need ~2.3 *billion* tokens. That ratio is why dropout 0.3, weight decay 0.1, random window offsets, token noise and validation-based checkpointing are all present. The next experiment I would run is a much smaller model with tied embeddings.

**Q4. How did you choose the hyper-parameters?**
By validation loss in separate tuning scripts — the assignment required the final script to contain only the chosen settings, no search. The levers were width, depth, head count, dropout, learning rate, weight decay, batch size and context length. *(Quote your own numbers here; do not invent any.)*

**Q5. Why RoPE instead of the sinusoidal encoding from Part A?**
RoPE puts relative position directly into the attention score — the score is a function of content and of *m − n* only — and it does so at every layer rather than once at the input. It has no parameters, works at any length, extrapolates better than a learned table, and keeps the residual stream free of positional signal so that capacity is spent on semantics. It is the standard in LLaMA, Mistral and GPT-NeoX.

**Q6. What is QK-norm and why did you add it?**
LayerNorm on each head's query and key vectors before the dot product. The attention logit grows with ‖q‖‖k‖; if those drift up during training the softmax saturates, attention entropy collapses, the softmax Jacobian vanishes and the loss spikes. Normalising bounds every logit by √d_head = 11.3 regardless of training dynamics, which is why I could train without gradient clipping or warm-up. In my code it comes *after* RoPE; the standard order is norm then rotate, and I would change that.

**Q7. Your QK-norm comes after RoPE. Is that a bug?**
Not a crash, but not the standard order. Precisely: the RMS/variance division *does* commute with the rotation, because rotations are orthogonal and preserve norms. What breaks the relative-position guarantee is LayerNorm's **mean subtraction** — the rotation does not fix the all-ones vector — and its **free per-dimension gain**. So RMSNorm with γ = 1, or γ tied within each rotated pair, would commute exactly. Two fixes: reorder to norm-then-rotate, or switch to RMSNorm, which is what models combining RoPE and QK-norm actually use.

**Q8. Why dropout 0.3? Isn't that very high?**
For large-scale pre-training, dropout is often 0 or 0.1 because the data is effectively infinite and there is nothing to overfit. Here the data is finite and tiny relative to the model, so overfitting is the entire problem; 0.3 on embeddings, attention probabilities and FFN outputs is what validation preferred. One asymmetry I would fix: GPT-2 also drops the attention output projection before its residual add, and mine does not, so the two residual branches are regularised unequally.

**Q9. What is the UNK-replacement trick in your dataset?**
Each non-special input token is replaced by `<|UNK|>` with probability 1/V ≈ 1/6000, labels untouched. As regularisation it is negligible — about 195 tokens per epoch out of 1.27 M, 0.015 %. Its real purpose is that the training OOV rate on this data is exactly zero, so without it the `<|UNK|>` embedding would receive **no gradient at all** and would stay at its random initialisation, making the model badly surprised by the first unseen character at test time.

**Q10. Why random offsets each epoch?**
Windows are fixed-length slices of one long stream, so without an offset the same 4,971 windows recur every epoch and the model can memorise exact window contents. Shifting the start by a random 0–255 re-cuts every window, so each token appears at different within-window positions, with different amounts of preceding context and different neighbours. It is the strongest augmentation here because it changes *every* window rather than a fraction of tokens, and it costs about 0.04 % of the data at the two ends.

**Q11. Why pack sentences into 256-token windows?**
Zero padding, so 100 % of every batch is useful compute; a constant batch shape, which helps memory and throughput; and more context than a 25-token sentence can offer. Costs: attention crosses sentence boundaries without document masking, and windows start mid-sentence — mitigated by the random offsets.

**Q12. How do you compute BPC, and why report it?**
Sum the per-token NLL in nats and divide by the number of characters times ln 2. Token perplexity depends on the tokenizer, so it cannot compare models with different tokenizers; BPC normalises by a tokenizer-independent unit. On this data there are 3.47 characters per token counting all tokens, so **BPC ≈ loss / 2.41**. One caveat I would state: these are Unicode code points, and for Devanagari that is not the same as what a reader would call characters, so this BPC is not comparable to an English-language figure.

**Q13. Which of your two reported metrics is more trustworthy?**
BPC. It accumulates `loss × n_tokens` and divides by total characters, so it is genuinely token-weighted. The reported *loss* is an unweighted mean of batch means, and my validation loader's last batch has 18 windows rather than 32, so that batch is over-weighted by 1.78× and the loss is slightly biased. Both are fixed the same way: weight by token count, or use `reduction='sum'`.

**Q14. What does your tokenizer's compression ratio mean?**
0.2603 tokens per character, i.e. about 3.84 characters per *billed* token — the evaluator subtracts one token per sentence. Lower is better here, since it means shorter sequences for the model. In practice most Hindi words come out as one or two tokens.

**Q15. Why is your OOV rate zero? Isn't that suspicious?**
Yes, and it is an artefact. The base vocabulary is every character seen during training, and the Part B evaluation corpus *is* part of the tokenizer's training data, so OOV = 0 is guaranteed by construction. On genuinely new text, unseen characters — emoji, rare conjuncts, other scripts — become UNK. Byte-level BPE would remove the possibility entirely.

**Q16. How long does tokenizer training take, and why is it fast?**
About 9 seconds for 5,798 merges over 57,651 lines, against a 2–3 hour budget. Instead of recounting all pairs after each merge, I maintain pair counts plus an inverted index from each pair to the set of words containing it, and update only the affected words. The remaining cost is the argmax, which is a linear scan over live pairs; a max-heap with lazy deletion would take it from O(P) to O(log P) per merge.

**Q17. Prove your incremental BPE update is correct.**
Two invariants: `pair_freqs[p]` equals the frequency-weighted count of p across all words, and `pair_to_words[p]` is exactly the set of words containing p. Both hold after the initial pass. A merge changes only words containing the best pair; for each, I subtract *all* its old pair contributions and add *all* its new ones, restoring both invariants for every pair it touches. Words without the pair are untouched, so their contributions stay valid. By induction the counts are exact at every step, so the greedy choice is identical to a full recount's.

**Q18. How did you make Part A fast?**
One fused QKV projection instead of 3h small matrices, so a single large GEMM saturates the hardware; fully batched multi-head attention via `view`/`transpose`/4-D `matmul` with no Python loop over heads, tokens or batch; the sinusoid table and causal mask precomputed once as buffers and sliced; library primitives throughout. The only loop in the forward pass is over layers, which is inherently sequential.

**Q19. What is tanh-clipped attention, and when would you use it?**
Scores are passed through τ·tanh(s), smoothly bounding them to (−τ, τ). It prevents attention-logit explosion while staying differentiable, unlike hard clipping; Gemma 2 uses the same idea. With τ = 1.5 the largest-to-smallest attention-weight ratio in a row is at most e³ ≈ 20, which over 256 keys caps any single token's weight at about 7 % — so it does not just trim outliers, it forces genuinely diffuse attention. It was a spec requirement for Part A; Part C trains in standard mode.

**Q20. Why must the mask be applied after the tanh?**
Because tanh(−∞) = −1. Masking first would turn every masked logit into a finite −τ, giving forbidden positions real attention weight — e^{−1.5} relative to a neutral position. The model would still run and produce plausible logits while silently violating causality, which is the worst class of bug. Masking after the tanh keeps them at exactly −∞ and hence exactly zero probability.

**Q21. How do you handle padding?**
Right-pad with id 0, `attention_mask` 0 at padding; pad **keys** are masked to −∞ before the softmax, which is what actually guarantees correctness, since it makes padding unable to influence any real position. I also zero attention outputs at padded query rows, but I would be honest that this part is cosmetic: the residual add re-injects the pad embedding and the FFN biases make those positions non-zero again. They are harmless because the loss and the grader discard them. In Part C training there is no padding at all.

**Q22. Why is `<|PAD|>` id 0, and what does `ignore_index=0` do?**
`collate_fn` pads with 0 and `CrossEntropyLoss(ignore_index=0)` excludes those positions from both the numerator and the denominator of the mean. The tokenizer reserves id 0 for PAD precisely so the three agree. In Part C training nothing is ever ignored, because every window is full.

**Q23. How did you select the final model?**
Validation loss after every epoch, saving only on improvement — early stopping by checkpoint selection, as the assignment required. I would volunteer that this makes the reported validation loss optimistically biased, because the checkpoint is chosen on the same split it is reported on; the hidden test perplexity is the only unbiased number.

**Q24. What is in your saved checkpoint?**
`{"model_state_dict": ..., "config": CONFIG}` in `best_model.pt`, where `CONFIG` has `vocab_size` filled in at run time, so the model can be rebuilt with `LanguageModel(config)` plus `load_state_dict` — which is exactly what `model_format_checker.py` does. One wrinkle: `state_dict` also contains my registered buffers (the per-layer RoPE `inv_freq`), so changing `d_head` would break a strict load on a *constant* rather than on a trained parameter. `persistent=False` would avoid that.

**Q25. How reproducible is your training?**
Seeds 42 for Python, NumPy, Torch and both CUDA generators, set at import; `cudnn.deterministic = True` and `benchmark = False`. Caveats I would state: `benchmark=False` also costs throughput; some CUDA reduction kernels remain non-deterministic; AMP's dynamic loss scaling can change which steps get skipped; and the validation window offset depends on how many random numbers were consumed before the validation dataset is constructed, so reordering earlier code shifts it.

**Q26. What initialisation did you use?**
PyTorch defaults — I wrote no initialisation code. That is defensible at 8 layers with pre-LN, since LayerNorm is scale-invariant and the residual stream only grows like √L, and the `nn.Linear` defaults happen to land near std 0.018, close to GPT-2's 0.02. The one genuinely off value is the embedding, which defaults to N(0, 1) against GPT-2's 0.02. If I were going deeper, the first change would be normal(0, 0.02) everywhere plus a 1/√(2L) factor on the two projections that write into the residual stream.

**Q27. Did your model overfit? How do you know?**
Compare train and validation loss per epoch in `metrics.json`: the gap and an eventual upturn in validation loss are the evidence, and the best checkpoint sits at the bottom of that curve. With 89 parameters per training token, overfitting is the expected outcome, not a surprise. *(Quote your own curve.)* Note that validation loss being *below* training loss in the early epochs is not evidence against overfitting — it is just dropout and UNK noise being active in training and off in validation.

**Q28. Why 8 heads of 128 rather than, say, 16 of 64?**
Both give d_model 1024 at identical parameter count and FLOPs, so it is purely a question of how the capacity is partitioned. More heads give more independent attention patterns per layer but a smaller subspace each, and smaller d_head makes the √d_head temperature smaller. d_head 128 is what large models typically use, and 8 heads was what tuning preferred. It is a cheap ablation I would run if asked to improve the model.

**Q29. Your `partc/utils.py` is empty. Is something unfinished?**
No — it is the template's placeholder, containing only `dummy_function`. I kept all the logic in `train_model.py` and never needed a utilities module, so the import is vestigial. I should have deleted it.

**Q30. What would you do with more time?**
In priority order: fix the QK-norm/RoPE ordering or switch to RMSNorm; add warm-up, a per-step cosine, and gradient clipping; try tied embeddings and a substantially smaller model, which I expect to generalise better at this data scale; raise the effective batch to tens of thousands of tokens with accumulation; add NFC normalisation and byte fallback to the tokenizer; replace the encode loop with a rank-based merge using a priority queue; write `generate()` with top-p sampling and a KV cache; and run proper ablations for each regulariser so the 0.3 dropout and the V-norm are evidence-backed rather than inherited.

## 5.2 Tokenisation questions

**Q31. What is BPE, in four sentences?** Start with a vocabulary of all characters. Count every adjacent symbol pair across the corpus, weighted by word frequency. Merge the most frequent pair everywhere into a new symbol and record the rule. Repeat until the vocabulary reaches the target size.

**Q32. What is the complexity of BPE training?** Naive: O(M · Σ|w|) for M merges, because every merge rescans every word. Incremental with an inverted index: per merge, O(P) for the argmax over P live pairs plus O(Σ_{w∋p}|w|) to update only affected words. A heap reduces the argmax to O(log P).

**Q33. How do you encode a new word?** Split into characters, append the end-of-word marker, apply every merge rule in learned order (or equivalently, repeatedly merge the adjacent pair with the lowest merge rank), then map symbols to ids with unknown symbols → UNK.

**Q34. Why must merges be applied in learned order?** Later rules are defined over symbols that only exist because earlier rules ran. Applying them in training order reproduces exactly the segmentation training produced. BPE is a replay of a merge history, **not** longest-match tokenisation.

**Q35. Is BPE encoding the same as greedy longest-match?** No, and this is a common misconception. Longest-match would pick the longest vocabulary entry at each position; BPE's result depends on merge *ranks*, and it can produce a segmentation containing shorter tokens than a longest-match would choose.

**Q36. How is whitespace handled losslessly here?** Split on single spaces with `split(" ")`, append `<|w|>` to every word; decode maps `<|w|>` back to a space and strips the final one. Consecutive spaces produce empty words, which become bare `<|w|>` tokens, so runs of spaces survive. `split()` would collapse them irrecoverably.

**Q37. Why an end-of-word marker at all?** Three reasons: it makes spaces recoverable without a separate space token; it distinguishes word-final pieces from word-internal ones, so `est<|w|>` and `est` are different tokens; and it stops merges from ever crossing word boundaries, which keeps the segmentation linguistically sane.

**Q38. What does `word_cache` do?** Maps a word (with its marker) to its final token ids. It is pre-filled with every training word by `train()` and grown lazily by `encode`, so encoding in-domain text is a dict lookup rather than 5,798 merge passes.

**Q39. What happens to the cache under multiprocessing?** Each worker gets a pickled copy and mutates only its own, so additions are discarded when the pool closes. The parent's cache is unchanged. The pre-filled entries still work, which is why it is a performance curiosity rather than a bug.

**Q40. How does your tie-break work?** `max(pair_freqs, key=pair_freqs.get)` returns the first maximal key in dict insertion order. That order is the initial first-seen order *as modified by every deletion and re-insertion during training*, since zeroed pairs are deleted and reappear at the back. Deterministic for a fixed corpus and order, but not lexicographic — which is why the assignment asks for an explicit rule and why the PDF's toy example can legitimately differ.

**Q41. Why `defaultdict`, and what is the pitfall?** It removes the key-existence check when incrementing. The pitfall is that *reading* a missing key inserts it, so a careless read grows the dict and perturbs the insertion order that the tie-break depends on. This code deletes zeroed entries explicitly to keep the structures clean.

**Q42. Byte-level vs character-level BPE?** Byte-level has a 256-symbol base so it never has OOV, which is why GPT-2 uses it. But a Devanagari code point is 3 UTF-8 bytes, so byte-level sequences for Hindi start ~3× longer and need a much larger vocabulary to recover. Character-level is the better fit here, at the cost of UNK for unseen characters.

**Q43. BPE vs WordPiece vs Unigram?** BPE merges the most *frequent* pair. WordPiece merges the pair that most increases likelihood, scoring c(ab)/(c(a)c(b)), so it prefers *surprisingly* frequent pairs. Unigram starts from a large vocabulary and prunes by likelihood loss, giving a probabilistic model over segmentations and supporting sampling.

**Q44. What is subword regularisation and would it help here?** Sampling different valid segmentations of the same text during training, so the model does not depend on one canonical split. It is a genuine regulariser, and on 1.27 M tokens with a 113 M-parameter model it is a plausible win — a good answer to "what else would you try?".

**Q45. Why vocabulary 6,000 rather than 30,000?** Three costs to a bigger vocabulary at this data scale: the embedding and head matrices grow by 2 × d per token (each 1024 floats here); more tokens become rare, so their embeddings are poorly trained, which the long-tail metric measures directly; and the data spreads thinner per token. The benefit is shorter sequences. With only 1.27 M tokens, 6,000 balances compression against sample efficiency.

**Q46. Why does tokenisation break perplexity comparisons?** A tokenizer with longer tokens makes fewer, harder predictions per sentence, so the per-token average changes without the model's description of the text changing. Compare BPC or per-word perplexity instead.

**Q47. What is the long-tail score measuring, exactly?** The fraction of **token types observed in the evaluation corpus** that appear fewer than 5 times. Note the denominator: it is observed types, not the vocabulary size, so it does not tell you what fraction of your 6,000 tokens are rare.

**Q48. What breaks if the test text contains a character you have never seen?** It becomes UNK. The model then predicts and is scored on UNK, and `decode` drops it, so the round trip loses it. Fixes: byte fallback for unseen characters, or byte-level BPE from the start.

**Q49. Why is the number of merges 5,798 and not 6,000?** The 6,000 includes 4 special tokens, the end-of-word token and 197 base characters: 6000 − 202 = 5,798.

**Q50. What would you change about the tokenizer?** NFC normalisation first, so visually identical Hindi strings share vocabulary entries; byte fallback so round-trips are always lossless; a rank-based encoder with a priority queue instead of replaying all 5,798 rules; treating tabs and newlines as boundaries rather than ordinary characters; and a held-out evaluation set so the compression and OOV numbers mean something.

## 5.3 Transformer theory questions

**Q51. What is a language model?** A probability distribution over token sequences, factorised by the chain rule into next-token conditionals, each computed by the network.

**Q52. Causal vs masked LM?** Causal predicts the next token from the left context only and therefore defines a proper sequence probability, enabling generation and perplexity. Masked predicts hidden tokens from both sides; better for understanding tasks, but it defines no sequence probability.

**Q53. Define perplexity.** The exponential of the average negative log-likelihood per token — the "effective branching factor". Uniform over V gives V; a perfect model gives 1.

**Q54. Why is cross-entropy the right loss?** It *is* the negative log-likelihood, and H(q,p) = H(q) + KL(q‖p), where H(q) is model-independent and KL ≥ 0 with equality iff p = q. So minimising it minimises the divergence to the data distribution.

**Q55. Gradient of softmax cross-entropy w.r.t. the logits?** p − y: predicted probabilities minus the one-hot target. Bounded in [−1, 1], which is why the output layer cannot explode.

**Q56. Why divide attention scores by √d_head?** Dot products of independent unit-variance vectors in d_head dimensions have variance d_head, so standard deviation √d_head. Scaling restores unit variance so the softmax does not saturate and its Jacobian p_i(δ_ij − p_j) does not vanish.

**Q57. What goes wrong if you divide by √d_model instead?** The temperature is wrong by a factor √(d_model/d_head) = √h. Here that is √8 = 2.83, so logits are nearly 3× too small and attention is far too diffuse. It trains, badly — a silent bug.

**Q58. Why multiple heads?** A single softmax expresses only one weighted average per position. h heads give h independent averages, so a position can attend to the previous token and the clause subject simultaneously. The cost is identical to one head of width d, since each head is d/h wide.

**Q59. What are Q, K, V intuitively?** Query: what I am looking for. Key: what I offer to be matched on. Value: what I hand over if I am chosen.

**Q60. What does the causal mask do, and how?** Adds −∞ above the diagonal so position i gets exactly zero weight on future positions, because e^{−∞} = 0. It is what makes teacher-forced parallel training possible: one forward pass gives T predictions, each with its legal context.

**Q61. Why are positional encodings needed?** Self-attention is permutation-equivariant — nothing in QKᵀ knows about order. Without positions the model cannot distinguish word orders, beyond the weak signal that the causal mask gives each position a different number of predecessors.

**Q62. Sinusoidal vs learned vs RoPE vs ALiBi?** Sinusoidal: fixed, additive, any length, relative positions linearly accessible. Learned: a table, flexible, hard-capped at the trained length. RoPE: rotate q and k, exactly relative, no parameters, applied every layer — today's standard. ALiBi: add a linear distance penalty to the scores, very cheap and strong at length extrapolation.

**Q63. Prove that sinusoidal encodings support relative positions.** For one frequency ω, the pair (sin ωp, cos ωp) at position p+k equals a rotation by ωk applied to the pair at p, by the angle-addition formulas. The rotation depends only on k, not on p. Note what this does *not* claim: the score is not automatically a function of p − q; relative reasoning is merely linearly accessible.

**Q64. Prove RoPE's relative property.** Rotations are orthogonal, so R_mᵀR_n = R_{n−m}, hence ⟨R_m q, R_n k⟩ = qᵀR_{n−m}k. Equivalently in complex form, rotating by e^{imθ} and e^{inθ} leaves Re[q k̄ e^{i(m−n)θ}]. Absolute position cancels exactly.

**Q65. Which dimensions does rotate-half pair up, and does it matter?** Dimension i with dimension i + d_head/2, i.e. the two halves of the vector, not adjacent dimensions. It does not matter which pairing you use as long as q and k use the same one, because the proof only needs R to be orthogonal and block-diagonal.

**Q66. Why does RoPE not rotate V?** Position should determine *where* a head looks, not *what* content is copied once chosen. Rotating V would make the copied content position-dependent, which is not the intent and empirically hurts.

**Q67. Pre-LN vs post-LN?** Post-LN normalises after the residual add, so the normalisation sits on the identity path; gradients near the output can be large and training is unstable without careful warm-up. Pre-LN normalises each sublayer's input, keeping the residual path clean; it trains stably without warm-up but needs a final LayerNorm, because the stream itself is never normalised.

**Q68. Why residual connections?** The Jacobian is I + ∂Z/∂X, so gradients reach early layers through the identity term without passing through a long product of Jacobians. They also give the residual-stream view: each block writes an additive update to a shared per-token vector.

**Q69. LayerNorm vs BatchNorm vs RMSNorm?** LN normalises over features within one token: batch-size independent, padding-safe, identical at train and test. BN normalises a feature across the batch: awkward for variable-length sequences and small batches, and needs separate train/test behaviour. RMSNorm drops the mean and β, so it is cheaper, similar in quality — and it is the form that commutes with RoPE.

**Q70. Derive LayerNorm's backward pass.** With g = γ ⊙ ∂L/∂y and σ = √(var+ε): ∂L/∂x_i = (1/σ)(g_i − mean(g) − x̂_i · mean(g ⊙ x̂)). It removes the gradient's mean and its component along x̂, i.e. projects orthogonal to **1** and x̂, then divides by σ. Consequence: scaling the input by c leaves the output unchanged and scales the input gradient by 1/c — LayerNorm is scale-invariant, which is why pre-LN networks tolerate a wide range of initialisation scales.

**Q71. What does the FFN do?** A position-wise non-linear transformation holding two thirds of each block's parameters. Attention moves information between positions; the FFN processes it within a position. It is often read as a key-value memory: up-projection rows are keys, the non-linearity gates them, down-projection rows are values.

**Q72. Why a 4× expansion?** Convention with good empirical support: enough width for the FFN to act as a useful memory without dominating the parameter count further. SwiGLU variants use ~8/3 × with three matrices to keep the parameter count equal.

**Q73. Why GELU over ReLU?** Smooth and differentiable everywhere, with a small negative lobe so there is no dying-neuron failure mode, and empirically better in Transformers. SwiGLU is better still at equal parameters.

**Q74. What is attention complexity?** O(T²d) time and O(T²) memory per layer per head for the scores, O(Td²) for the projections and FFN. The crossover is T = 6d; at T = 256 and d = 1024, attention is **4 %** of the per-layer FLOPs and the FFN is 64 %.

**Q75. So is quadratic attention a problem in your project?** No, and I can quantify it: 0.268 GFLOP of 6.711 GFLOP per layer. It would become the dominant term only past T ≈ 6,144. At 256 tokens the model is projection- and FFN-bound.

**Q76. What is a KV cache?** During generation, store each layer's past keys and values so a new token computes only its own q, k, v and attends to the cache — O(Td) per token instead of recomputing O(T²d). Memory is 2·L·T·d values; here 4.19 M values, 8.4 MB in fp16.

**Q77. What is multi-query / grouped-query attention?** Share K and V across all heads (MQA) or across groups of heads (GQA), so the KV cache shrinks by the sharing factor. It is a decoding-memory optimisation; GQA is the usual compromise, preserving most of the quality.

**Q78. What is FlashAttention?** Exact attention computed in tiles in on-chip SRAM, recomputing what it needs in the backward pass so the T×T matrix is never written to HBM. Same output, far less memory traffic, and it removes the O(T²) *memory* cost while keeping the O(T²) FLOPs.

**Q79. What is teacher forcing, and what is exposure bias?** Teacher forcing feeds the true previous tokens during training. At generation the model consumes its own predictions, so it encounters prefixes it never saw and errors compound — that mismatch is exposure bias.

**Q80. Greedy vs beam vs top-k vs top-p vs temperature?** Greedy takes the argmax: deterministic and repetitive. Beam keeps the B best prefixes: good for low-entropy tasks like translation, bland for open-ended text. Temperature rescales the logits. Top-k samples among the k most likely; top-p among the smallest set with cumulative mass ≥ p, which adapts to how peaked the distribution is and is the usual default.

**Q81. What is weight tying?** Using the transpose of the input embedding as the output projection. It saves V·d parameters — 6.14 M here, 5.4 % of this model — and adds the inductive bias that a token's input and output representations agree, which helps most on small data.

**Q82. What is attention entropy collapse?** As attention logits grow, the distributions become nearly one-hot, the softmax Jacobian vanishes, learning in the attention stalls and the loss spikes. QK-norm and soft-capping both prevent it by bounding the logits.

**Q83. What is the residual stream view?** Each token has a shared vector; every block reads from it and writes an additive update back, so the network refines a representation iteratively rather than transforming it wholesale. Attention heads move information between positions; FFNs transform within a position.

**Q84. Encoder-decoder vs decoder-only?** Encoder-decoder (T5, the original Transformer) has a bidirectional encoder plus a decoder with cross-attention — natural for seq2seq with a clear input/output split. Decoder-only is simpler, shares all parameters across the whole sequence, and scales better for general generation; it is what GPT and this project use.

**Q85. If you removed positional information entirely, would a causal Transformer still know order?** Partly. The causal mask gives position i exactly i+1 visible tokens, so the model can infer absolute position from the *amount* of context — this is the "NoPE" result. It works surprisingly well but explicit positions still help, especially for length generalisation.

## 5.4 Training and optimisation questions

**Q86. Adam vs AdamW?** Adam adds L2 as a gradient term, which the adaptive denominator then divides by √v̂ — so parameters with large gradients get *less* regularisation and the decay strength couples to the gradient scale. AdamW applies the decay directly to the parameters, decoupled from the adaptive scaling, so it behaves like true shrinkage and makes LR and decay independent knobs.

**Q87. Why bias correction in Adam?** m and v start at zero, so m_t = (1−β₁)Σβ₁^{t−i}g_i has expectation ḡ(1−β₁^t) for stationary gradients — biased towards zero, severely at small t. Dividing by 1−β₁^t removes it. Because β₂ = 0.999, v's bias persists for roughly 1,000 steps, which is one of the two motivations for warm-up.

**Q88. Why exclude biases and LayerNorm parameters from weight decay?** Decaying a LayerNorm gain towards zero actively fights the normalisation it exists to perform, and biases are few and carry little overfitting risk. In this code the split is `p.dim() >= 2`, a one-line proxy for "is this a weight matrix", which correctly catches all norms and biases.

**Q89. Does your weight decay apply to the embedding?** Yes — `nn.Embedding.weight` is 2-D, so it is in the decay group. Some recipes exclude embeddings deliberately; that is a legitimate ablation.

**Q90. Why warm-up, and why did you get away without it?** Warm-up exists because Adam's second-moment estimate is unreliable for the first ~1/(1−β₂) steps and because early large updates can blow up attention logits. I got away without it because the peak LR is small (1e-4), the network is pre-LN so the residual path is clean, and QK-norm bounds the attention logits directly — removing the specific failure mode warm-up guards against.

**Q91. Why cosine decay?** Large steps early for fast progress, small steps late to settle, and smooth throughout so momentum never sees a cliff. The flat tail also makes late checkpoints stable and comparable, which matters when selecting by validation loss.

**Q92. What is wrong with stepping the scheduler per epoch?** Nothing is *wrong*, but across 9,300 optimiser steps the LR takes only 30 distinct values — a staircase rather than a curve. `T_max = 30 × 310` with a per-step call is strictly smoother at no cost.

**Q93. What does dropout do at train and test time?** Train: zero each element with probability p and scale survivors by 1/(1−p), so the expectation is unchanged while variance p/(1−p)·x² is injected. Test: the identity, no rescaling needed.

**Q94. Dropout on attention probabilities — doesn't that break the convex combination?** Yes, per sample: after dropout the row no longer sums to 1, so the output is not a convex combination of values. But it is **unbiased** in expectation, since E[Σ p̃_j v_j] = Σ p_j v_j. GPT-2 does the same thing.

**Q95. Mixed precision: why is a GradScaler needed?** fp16's smallest normal value is ~6e-5, so small gradients underflow to exactly zero and those parameters silently stop learning. Scaling the loss by S makes every gradient S× larger by linearity; `scaler.step` un-scales, checks for inf/NaN and skips the step if found; `scaler.update` halves S after an overflow and doubles it after a clean run.

**Q96. fp16 vs bf16?** bf16 has fp32's 8-bit exponent with fewer mantissa bits, so the *range* matches fp32 and underflow is a non-issue — no loss scaling needed. It requires Ampere or newer; a V100 is fp16-only, which is why this project uses a scaler.

**Q97. Where exactly does gradient clipping go with AMP?** `scaler.scale(loss).backward()`, then `scaler.unscale_(optimizer)`, then `clip_grad_norm_`, then `scaler.step`, then `scaler.update`. Clipping *before* un-scaling compares a norm inflated by S ≈ 65,536 against a threshold of 1.0 and annihilates every gradient — the most common AMP bug.

**Q98. What is the Chinchilla scaling law, and where does your project sit?** Compute-optimal training uses roughly 20 tokens per parameter, with loss following a power law in both. This project is at 0.011 tokens per parameter, about 1,800× below optimal — compute-optimal for 1.27 M tokens would be ~64 k parameters.

**Q99. What is label smoothing, and would it help?** Replace the one-hot target with (1−ε) on the target and ε/V elsewhere, which penalises over-confidence and improves calibration. Not used here. It is a plausible addition given the overfitting regime, though it makes perplexity slightly worse by construction, so it would need care given the evaluation metric.

**Q100. Why does your validation loss come out below training loss early on?** Dropout 0.3 and UNK noise are active during training and off during validation, so the training number is measured on a handicapped model. It is expected, not a bug.

**Q101. Is your reported validation loss unbiased?** No, twice over. The checkpoint is selected on the same split that is reported, which biases it optimistically; and the average is an unweighted mean of batch means whose last batch has 18 of 32 windows. The hidden test perplexity is the unbiased number.

**Q102. How would you compute validation loss correctly?** Accumulate `loss × n_tokens` (or use `reduction='sum'`) and divide by the total token count. My BPC path already does exactly this, which is why BPC is the more trustworthy of my two metrics.

**Q103. Estimate your training compute.** 6ND ≈ 6 × 1.131e8 × 3.81e7 ≈ 2.6 × 10¹⁶ FLOPs. At ~30 TFLOP/s fp16 on a V100 that is about 14 minutes of pure math, so the real wall-clock is dominated by data loading, Python overhead and kernel launches rather than arithmetic.

**Q104. Estimate activation memory for one training step.** Logits 16 × 256 × 6000 = 24.6 M values (49 MB fp16); attention matrices 16 × 8 × 256 × 256 = 8.4 M values per layer (16.8 MB); FFN hidden 16 × 256 × 4096 = 16.8 M per layer (33.6 MB) — a few hundred MB of stored activations across 8 layers. Plus fp32 parameters 452 MB, gradients 452 MB and AdamW's two moments 904 MB, so roughly 2 GB fixed. It fits in 32 GB with enormous headroom, which is itself an argument for a bigger batch.

**Q105. Your effective batch is 4,096 tokens. Comment.** It is very small — GPT-2 used ~0.5 M — so each gradient is noisy, which is an uncomfortable combination with no warm-up and no clipping. There is no gradient accumulation, and the memory budget above shows a far larger batch would fit. Raising it, with the cosine moved to per-step, is one of the first changes I would make.

## 5.5 Implementation and coding questions

**Q106. Write scaled dot-product attention with a causal mask.**
```python
def attention(q, k, v):                      # (B, h, T, d_h)
    T, d = q.size(-2), q.size(-1)
    s = q @ k.transpose(-2, -1) / d ** 0.5
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v
```

**Q107. How do you split and merge heads?** Split: `x.view(B, T, h, d_h).transpose(1, 2)` → (B, h, T, d_h). Merge: `x.transpose(1, 2).reshape(B, T, h*d_h)`. The merge needs `reshape` rather than `view` because the tensor is non-contiguous after the transpose.

**Q108. Implement RoPE.**
```python
inv = 1.0 / 10000 ** (torch.arange(0, d, 2).float() / d)
ang = torch.outer(torch.arange(T).float(), inv)       # (T, d/2)
ang = torch.cat([ang, ang], -1)
cos, sin = ang.cos(), ang.sin()
def rot(x):
    x1, x2 = x.chunk(2, -1)
    return torch.cat([-x2, x1], -1)
q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
```

**Q109. Why does `nn.Linear` need transposed weights?** It stores `weight` as (out, in) and computes xWᵀ, so any matrix written in maths convention (in, out) must be transposed before being copied in.

**Q110. Explain your `set_weights` for Q/K/V.** Each file block is (d_head, d_model) — a row-block of the full maths-convention W_Q stacked over heads. `cat(dim=0)` rebuilds W_Q as (d, d); `.T` converts it to `Linear` layout; then Q, K and V are stacked on dim 0 into the (3d, d) fused weight, in the same order the forward pass `split`s them. Both orderings are forced: rows index outputs, `split` wants Q first, and `view(B, T, h, d_h)` assigns the first d_head features to head 1.

**Q111. How would you catch a wrong head ordering?** You cannot catch it by shape or by eyeballing the loss — it runs and looks plausible. You catch it by comparing against reference outputs with `allclose(atol=1e-4)`, which is exactly what the grader does, or by a unit test that permutes heads and asserts the output changes in the expected way.

**Q112. What is `register_buffer` and why use it?** Tensor state that is not a parameter — no gradient, not optimised — but that moves with `.to(device)` and is saved in `state_dict`. Used here for the sinusoid table, causal mask and RoPE frequencies. One gotcha: because it is in `state_dict`, changing a shape-determining hyper-parameter breaks a strict load on a constant; `persistent=False` avoids that.

**Q113. What happens if you put layers in a plain Python list instead of `nn.ModuleList`?** Their parameters are never registered, so `.parameters()` misses them, the optimiser never sees them, `.to(device)` never moves them and `state_dict` never saves them. The model runs and trains the *other* layers — a silent, devastating bug.

**Q114. Describe your dataset construction for next-token prediction.** Encode every sentence, concatenate all ids into one stream, pick a random offset in [0, 255], then slice 257-token windows; input = the first 256, labels = the last 256. One 257-slice gives 256 supervised pairs.

**Q115. Why `drop_last=True` on the training loader?** It keeps every step exactly 16 × 256 = 4,096 tokens, so step size, memory and throughput are constant and the loss average over batch means is unbiased. It costs 11 windows per epoch out of 4,971.

**Q116. Why is `attention_mask` all ones in training, and does that matter?** Every window is exactly 256 tokens, so there is never any padding. It matters only as waste: two `masked_fill` calls and a broadcast multiply per layer per step that provably do nothing.

**Q117. Walk me through a complete shape trace for one training step.** `input_ids` (16, 256) → embed (16, 256, 1024) → dropout → per block: LN (16,256,1024) → qkv (16,256,3072) → split 3× (16,256,1024) → view+transpose (16,8,256,128) → RoPE+norm → scores (16,8,256,256) → masks → softmax → dropout → @v (16,8,256,128) → transpose+reshape (16,256,1024) → o_mat → residual → LN → up (16,256,4096) → GELU → ffn_norm → down (16,256,1024) → dropout → residual. After 8 blocks: final LN → head (16,256,6000) → `view(-1, 6000)` = (4096, 6000) against labels (4096,).

**Q118. How do you verify a from-scratch Transformer?** Five tests, in increasing strength: (1) shapes at every step; (2) compare against reference outputs with `allclose(atol=1e-4)`, as the grader does; (3) **causality** — change a future token and assert earlier positions' logits are bit-identical; (4) **padding invariance** — right-pad a sequence and assert the real positions' logits are unchanged; (5) **overfit a single batch** to near-zero loss, which proves the optimiser path and the loss wiring are correct.

**Q119. How many parameters does your model have? Derive it.** 113,098,752. Embeddings plus untied head: 2 × 6000 × 1024 = 12,288,000. Per block: qkv 3d² = 3,145,728, o d² = 1,048,576, FFN up 4d²+4d = 4,198,400, FFN down 4d²+d = 4,195,328, ffn_norm 8,192, two block LNs 4,096, q/k/v norms 768 → 12,601,088. Times 8 = 100,808,704, plus the final LayerNorm 2,048.

**Q120. Where is the one-line fix for each of your three biggest quirks?** Restore Part A: copy `model_parta.py` over `parta/model.py`. Fix the biased validation loss: accumulate `loss * n_tokens` and divide by total tokens. Fix the RoPE/QK-norm order: move the norm before the rotation, or swap `nn.LayerNorm` for RMSNorm with a tied gain.

## 5.6 Curveballs, and presenting the project honestly

**Q121. Did you use an LLM to write this?** Answer truthfully. The course rules forbade LLM-written solution code and allowed LLMs only for debugging help, to be declared in the write-up. If that is what you did, say so plainly and move on; what you will be judged on is whether you can explain and defend the code, which is what this document is for.

**Q122. Your `run_parta.sh` crashes on your own repository. Explain.** After the Part A deadline I evolved `parta/model.py` for Part C, which the course allowed, and kept the graded Part A version as `model_parta.py`. `check.py` imports `load_model` from `model.py`, which the Part C model does not define. Re-running Part A needs the file swapped back. Better engineering would have been one module with a config flag, or a separate model file under `partc/`.

**Q123. Is your V-norm a real technique?** Not a published standard one, no. QK-norm is well-established — ViT-22B, OLMo 2, Gemma 3 — but normalising V is my own addition. It bounds what each head writes into the residual stream, which fits this project's heavy-regularisation theme, but I have not ablated it and I would not claim it as a known method.

**Q124. Your tokenizer scores OOV 0.0000. Is that real?** No, it is structural. The base vocabulary is every character seen in training, and the evaluation corpus is part of the tokenizer's training data, so zero is guaranteed. On held-out text it would be non-zero. I would want a proper held-out tokenizer test before quoting any of those metrics as quality measures.

**Q125. Why not just use a bigger vocabulary?** Shorter sequences, but bigger embedding and output matrices, more rare tokens with undertrained embeddings, and the same 1.27 M tokens spread thinner. At this data scale 6,000 balances compression against sample efficiency; at 100× the data I would go to 32–64 k.

**Q126. Is your perplexity comparable to someone else's on this task?** Only if they use the same tokenizer. Otherwise compare BPC — and even then, note that mine is bits per Unicode code point, which for Devanagari differs from any natural notion of "character".

**Q127. What is the single biggest weakness of this project?** The data-to-parameter ratio: 0.011 tokens per parameter against a sensible 20. Everything else — the heavy dropout, the extra normalisation, the augmentations, the early stopping — is a consequence of that choice rather than an independent design decision. If I were starting again I would sweep model size downward first and expect a much smaller model with tied embeddings to win.

**Q128. Suppose your training loss diverged at epoch 3. How would you debug it?** In order: check whether the GradScaler is skipping many steps, which would say the gradients themselves are blowing up rather than the scaler misbehaving; log the attention-logit magnitudes and the attention entropy per layer, since entropy collapse is the classic cause; log the gradient norm per parameter group to find which block is responsible; then intervene — add a short linear warm-up, clip the gradient norm to 1.0, and reduce the peak LR. Given QK-norm is already bounding the logits, my first suspicion would actually be the un-scaled embedding init or the missing warm-up interacting with the tiny 4,096-token batch.

**Q129. How would you scale this to 100 GB of Hindi?** A SentencePiece or byte-level tokenizer with a 32–64 k vocabulary and NFC normalisation; a streaming, sharded data loader rather than materialising a token list in memory; distributed training with DDP or FSDP; bf16 instead of fp16, which removes the loss scaler; FlashAttention and `torch.compile`; a longer context, at which point the attention term stops being 4 % of the FLOPs; per-step warm-up plus cosine with gradient clipping; dropout near 0, since at that data volume overfitting stops being the binding constraint; and model size chosen from scaling laws rather than from a validation sweep.

**Q130. What would you measure beyond perplexity?** Generation quality (human or LLM judges) once a `generate()` exists; downstream task performance after fine-tuning — classification, NER, QA in Hindi; calibration, since a language model's probabilities should be usable; per-domain perplexity to find where it is weak; and a held-out tokenizer evaluation for honest OOV and compression numbers.

**Q131. If you had to delete one of your regularisers, which and why?** The UNK noise, as a *regulariser* — 195 corrupted tokens per epoch out of 1.27 M is 0.015 % of the data and cannot be doing meaningful work. But I would keep the mechanism, because its real function is to give the `<|UNK|>` embedding any gradient at all. If I wanted that effect more cheaply I would initialise the UNK embedding to the mean of the trained embeddings instead.

**Q132. How should I read your results?** Two of my three result groups are solid and one is not yet filled in, and I would say so up front. Part A's 100/100 logit match is a hard, externally-graded result. Part B's metrics are real but measured on data the tokenizer trained on, so they are optimistic by construction. Part C's numbers come from my own `metrics.json`, and the honest framing is the train–validation gap and the comparison against the unigram baseline of 7.10 nats, not the perplexity in isolation.

> **How to present the project honestly — the general rule.** Be precise about what was given (the spec, the test weights, the graders, the data) and what you built (all of the model, tokenizer and training code). Quote only measured numbers. Volunteer the caveats in §0.4 before being asked. Frame improvements as experiments you would run, not as things you did. The strongest impression you can leave is not "this project was perfect" — it is "this person knows exactly where the edges of their own work are."

---

# Part 6 · Reference

## 6.1 Formula sheet

| Concept | Formula |
|---|---|
| Chain rule | $P(x_{1:T}) = \prod_t P(x_t\mid x_{<t})$ |
| NLL / cross-entropy | $\mathcal L = -\frac1N\sum_t\log p(x_t\mid x_{<t})$ |
| CE decomposition | $H(q,p) = H(q) + D_{\mathrm{KL}}(q\|p)$, $D_{\mathrm{KL}}\ge0$ |
| Perplexity | $\mathrm{PPL} = e^{\mathcal L}$ |
| Bits per character | $\mathrm{BPC} = \dfrac{\mathcal L N_{tok}}{N_{char}\ln 2} = \dfrac{\log_2\mathrm{PPL}}{\text{chars/token}}$ |
| **BPC on this data** | $\mathrm{BPC} \approx \mathcal L / 2.406$ (3.47 chars/token) |
| Softmax | $p_i = e^{z_i}/\sum_j e^{z_j}$; shift-invariant |
| Softmax Jacobian | $\partial p_i/\partial z_j = p_i(\delta_{ij}-p_j)$ |
| CE gradient | $\partial L/\partial z = p - y$ |
| Attention | $\mathrm{softmax}\big(QK^\top/\sqrt{d_h} + M\big)V$ |
| Score variance | $\mathrm{Var}(q\cdot k) = d_h$ for unit-variance components |
| QK-norm logit bound | $|q\cdot k|/\sqrt{d_h}\le\sqrt{d_h} = 11.31$ for $d_h = 128$ |
| Tanh soft-cap | $S\leftarrow\tau\tanh S$; max weight ratio $\le e^{2\tau}$; $\tau{=}1.5\Rightarrow 20.1$ |
| Multi-head | $\mathrm{Concat}(\text{head}_1..\text{head}_h)W_O$, $d_h = d/h$ |
| Causal mask | $M_{ij} = 0$ if $j\le i$, else $-\infty$ |
| Sinusoidal PE | $PE_{(p,2i)} = \sin(p/10000^{2i/d})$, $PE_{(p,2i+1)} = \cos(p/10000^{2i/d})$ |
| Sinusoid shift | $(\sin\omega(p{+}k),\cos\omega(p{+}k))^\top = R(\omega k)(\sin\omega p,\cos\omega p)^\top$ |
| RoPE | rotate pair *i* by $m\theta_i$, $\theta_i = 10000^{-2i/d_h}$ |
| RoPE relative property | $\langle R_mq, R_nk\rangle = q^\top R_{n-m}k$ |
| Rotate-half | $x\cos\phi + \mathrm{rot}(x)\sin\phi$, $\mathrm{rot}([x_1,x_2]) = [-x_2, x_1]$ |
| LayerNorm | $y = \gamma(x-\mu)/\sqrt{\sigma^2+\epsilon} + \beta$ |
| **LayerNorm backward** | $\dfrac{\partial L}{\partial x_i} = \dfrac1\sigma\Big(g_i - \overline g - \hat x_i\overline{g\hat x}\Big)$, $g = \gamma\odot\partial L/\partial y$ |
| GELU | $x\Phi(x) = \frac x2(1+\mathrm{erf}(x/\sqrt2))$ |
| Pre-LN block | $X \mathrel{+}= \mathrm{MHA}(\mathrm{LN}_1(X))$; $X \mathrel{+}= \mathrm{FFN}(\mathrm{LN}_2(X))$ |
| FFN | $\mathrm{GELU}(xW_1+b_1)W_2+b_2$, hidden $4d$ |
| Inverted dropout | $\tilde x = xm/(1-p)$, $m\sim\mathrm{Bern}(1-p)$; $\mathbb E[\tilde x] = x$, $\mathrm{Var} = x^2p/(1{-}p)$ |
| Residual variance growth | $\mathrm{Var}(x^{(L)})\approx\mathrm{Var}(x^{(0)}) + L\sigma^2$ → init scale $1/\sqrt{2L}$ |
| Adam | $m = \beta_1m+(1{-}\beta_1)g$; $v = \beta_2v+(1{-}\beta_2)g^2$; bias-correct; $\theta \mathrel{-}= \eta\hat m/(\sqrt{\hat v}+\epsilon)$ |
| Adam bias | $\mathbb E[m_t] = \bar g(1-\beta_1^t)$ |
| AdamW | additionally $\theta \mathrel{-}= \eta\lambda\theta$, decoupled |
| Cosine LR | $\eta_t = \eta_{\min} + \frac12(\eta_{\max}-\eta_{\min})(1+\cos(\pi t/T_{\max}))$ |
| Params per block | $\approx 12d^2$ ($4d^2$ attention + $8d^2$ FFN) + 18,176 here |
| Total params | $2Vd + L(12d^2 + \text{norms, biases}) + 2d$ |
| Training FLOPs | $\approx 6ND$ |
| Per-layer FLOPs | $24Td^2 + 4T^2d$; attention share $= \frac{T}{6d+T}$ |
| Attention/FFN crossover | $T = 6d$ (here 6,144) |
| KV cache size | $2LTd$ values |
| Chinchilla | ≈ 20 tokens per parameter |
| BPE compression (evaluator) | $(\sum\text{tokens} - n_{\text{sent}})/\sum\text{chars}$ |
| Long-tail score | $|\{\text{types with freq}<5\}|/|\text{types observed}|$ |

## 6.2 Numbers to memorise

**The model [verified]**
- **113,098,752** parameters · d_model 1024 · 8 heads × d_head 128 · 8 layers · FFN 4096 · vocab 6000 · untied embeddings
- per block **12,601,088** (FFN 66.7 %, attention 33.3 %) · embeddings+head **12,288,000** = 10.9 % of the model
- AdamW groups: **112,951,296** decayed / **147,456** not
- seven normalisation sites per block in Part C, three in Part A

**The data [measured]**
- train 50,000 lines / 4,419,766 chars · valid 5,000 / 443,492 · tokenizer corpus 7,651 / 1,097,610
- Part C tokenizer corpus = **57,651 lines**

**Tokens and steps [prior run + verified arithmetic]**
- ≈ **1,273,034** train tokens, **127,849** validation tokens
- **25.46** tokens/sentence · **3.47** chars per token (all) · **3.77** (content only) · **3.84** (billed, from compression 0.2603)
- ≈ **4,971** windows → **310** steps/epoch → **4,096** tokens/step → **1,269,760** tokens/epoch → **38.09 M** over 30 epochs
- validation: **498** windows → 16 batches = 15 × 32 + 1 × **18**
- **88.8** parameters per training token · **0.0113** tokens per parameter (Chinchilla wants ~20)

**Training [verified]**
- batch 16 · context 256 · LR 1e-4 → 1e-5 cosine over 30 epochs, stepped per epoch · wd 0.1 on ≥2-D · dropout 0.3 · UNK noise 1/V ≈ 195 tokens/epoch · AMP fp16 + GradScaler · seed 42 · no warm-up, no clipping, no custom init
- compute ≈ **2.59 × 10¹⁶** FLOPs ≈ 14 min of pure fp16 math on a V100
- per layer per sequence: 6.711 GFLOP, of which attention **4.0 %**, projections 32.0 %, FFN **64.0 %**

**Metrics [verified conversions]**
- uniform baseline 8.699 nats = PPL 6,000 = BPC 3.62
- **[prior run]** unigram baseline 7.10 nats = PPL ≈ 1,212 = BPC 2.95
- **BPC ≈ loss / 2.41**; loss 4.0 → PPL 54.6, BPC 1.66

**Part A and B [prior run]**
- Part A **100/100** logits matched at atol 1e-4 on both cases; CPU 2.2 s and 4.7 s
- case1 d 128, 4 × 32, 8 layers, vocab 10k, standard · case2 d 256, 8 × 32, 6 layers, vocab 20k, tanh-clipped τ 1.5
- tokenizer: 197 base chars + 5,798 merges + 5 reserved = 6,000; trains in ≈ 9 s
- compression **0.2603** · OOV **0.0000** · long-tail **0.2215** · consistency **True**

## 6.3 Glossary

- **Abugida** — a script where consonants carry an inherent vowel, modified by vowel signs. Devanagari is one.
- **Akshara** — a written syllable in Indic scripts; often several Unicode code points.
- **AMP** — automatic mixed precision: fp16 compute with fp32 master weights.
- **Autoregressive** — predicting one token at a time, conditioned on all previous ones.
- **BPC** — bits per character; a tokenizer-independent loss measure. Here, bits per *code point*.
- **BPE** — byte pair encoding; a tokenizer built by greedily merging the most frequent adjacent pair.
- **Causal mask** — the additive −∞ mask that prevents attention to future positions.
- **Chinchilla scaling** — the finding that compute-optimal training uses ~20 tokens per parameter.
- **Code point** — one Unicode scalar value, e.g. U+0915 क. Python's `len` counts these.
- **Cosine annealing** — a learning rate following half a cosine from maximum to minimum.
- **Danda (।)** — the Devanagari full stop. One of the most frequent tokens in this corpus.
- **Decoder-only** — a Transformer with only causally-masked self-attention blocks. GPT, and this project.
- **Dropout** — randomly zeroing activations during training, with 1/(1−p) rescaling of survivors.
- **Early stopping** — choosing the epoch with the best validation performance; here by checkpoint selection.
- **Entropy collapse** — attention distributions becoming nearly one-hot as logits grow, stalling learning.
- **End-of-word marker `<|w|>`** — appended to every word by this tokenizer; decodes back to a space.
- **Exposure bias** — the train/test mismatch created by teacher forcing.
- **FlashAttention** — exact attention computed in SRAM tiles, never materialising the T×T matrix in HBM.
- **GELU** — Gaussian error linear unit, $x\Phi(x)$.
- **GQA / MQA** — grouped-query / multi-query attention: sharing K and V across head groups or all heads.
- **GradScaler** — dynamic loss scaling that makes fp16 gradients representable.
- **Halant / virama (्)** — the sign that removes a consonant's inherent vowel, forming conjuncts.
- **Inverted index** — here, the map from a symbol pair to the set of words containing it; the basis of fast BPE.
- **KV cache** — stored past keys and values, making generation O(Td) per token instead of O(T²d).
- **LayerNorm** — per-token feature normalisation with a learned scale and shift.
- **Logits** — unnormalised scores before the softmax.
- **Matra** — a dependent vowel sign in Devanagari, e.g. ा ि ी े ो.
- **NoPE** — no positional encoding; a causal Transformer still infers position from context length.
- **OOV** — out-of-vocabulary; here, anything mapped to `<|UNK|>`.
- **Packing** — concatenating sequences into fixed-length windows to eliminate padding.
- **Perplexity** — the exponential of the average NLL; the effective branching factor.
- **Pre-LN / post-LN** — LayerNorm inside the residual branch vs. after the residual add.
- **QK-norm** — normalising queries and keys per head before the dot product, bounding attention logits.
- **Residual stream** — the shared per-token vector that every block reads from and adds into.
- **RMSNorm** — LayerNorm without mean subtraction or β; the form that commutes with RoPE.
- **RoPE** — rotary positional embedding: rotate q and k by an angle proportional to position.
- **Soft-capping** — smoothly bounding logits with τ·tanh(·).
- **Subword regularisation** — sampling among valid segmentations during training.
- **Teacher forcing** — training on ground-truth previous tokens rather than the model's own.
- **Tied embeddings** — sharing the input embedding and the output projection.
- **Weight decay** — shrinking weights each step; decoupled from the adaptive scaling in AdamW.

## 6.4 A 7-day study plan

**Day 1 — the story and the corrections (2–3 h).** Read Chapter 0 twice and say the 60-second pitch out loud three times until it is under a minute. Then read **Chapter 1 in full** — the corrections are the part of this document that changes what you would say in an interview, and C1 (BPC), C5 (initialisation) and C6 (RoPE × QK-norm) are the three most likely to come up.

**Day 2 — foundations (3 h).** Part 1. On paper, from memory: the softmax-cross-entropy gradient, the PPL↔BPC conversion including the 2.406 divisor, the Adam bias-correction derivation, and **the LayerNorm backward pass** (§1.8) — that last one is the derivation most candidates cannot do.

**Day 3 — Transformer theory (3 h).** Part 2. On paper: the √d variance proof, the sinusoidal shift-as-rotation proof, and the RoPE relative-position proof in both the complex and matrix forms. Then write scaled dot-product attention with a causal mask (Q106) and RoPE (Q108) from memory, without looking. Finish by reciting the FLOP table in §2.12 — "attention is 4 % here" is a line that lands.

**Day 4 — the tokenizer (2–3 h).** Part 3 plus §4.5. Trace the toy corpus by hand for three merges and see the tie at merge 2 for yourself. Open `partb/bpe_tokenizer.py` and explain every function aloud. State the incremental-update invariant and prove it. Be ready for "complexity of BPE training" and "complexity of encoding an unseen word".

**Day 5 — the model code (2–3 h).** §4.2–4.6. Trace shapes through both model files (the tables in §4.3 and Q117). Explain `set_weights` and the PDF shape mismatch without notes — including *why* both orderings are forced. Derive 113,098,752 on paper.

**Day 6 — training, and your own numbers (2 h).** §4.7–4.12. Explain packing, offsets, UNK noise, the AdamW groups, the cosine staircase, AMP, and checkpoint selection. **Then fill in the results table in §4.11 from your own `metrics.json`** — this is the single highest-value hour in the plan, because everything else is already written down and those numbers are not.

**Day 7 — mock interview and the quirk list (2 h).** Have someone pick 30 random questions from Part 5; answer each in under a minute, using the four-beat pattern. Mark every stumble and reread that section. Then read §4.13 end to end and pick the **five** quirks you will volunteer unprompted. Close with Q127 ("biggest weakness") and Q130 ("what next") rehearsed out loud.

> **Key idea for the whole week:** interviewers reward precision, honesty and arithmetic. *"113 M parameters on 1.27 M tokens — 0.011 tokens per parameter against Chinchilla's 20 — so I regularised heavily, augmented with random offsets, and early-stopped on validation loss"* is worth ten times *"it was a big model and I used dropout"*. Learn the three numbers, learn the four proofs, and own the quirk list before anyone finds it for you.

---

*End of notes. Second edition: corrected against a full line-by-line reading of every file in the repository. Numbers tagged **[prior run]** should be re-measured before you rely on them; the results table in §4.11 is the one thing only you can fill in.*

