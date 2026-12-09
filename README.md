# Hindi Language Model

A decoder-only Transformer language model for Hindi, built from scratch in PyTorch, together with its own Byte-Pair-Encoding (BPE) tokenizer.

- **Tokenizer:** BPE implemented from scratch (6,000-token vocabulary)
- **Model:** 8-layer causal Transformer, about 113M parameters
- **Training:** next-token prediction with AdamW and a cosine learning-rate schedule

## Contents
1. [Project structure](#project-structure)
2. [Architecture](#architecture)
3. [Setup](#setup)
4. [How to run](#how-to-run)
5. [Verifying the model](#verifying-the-model-optional)

## Project structure

```
.
├── data/
│   ├── tokenizer_corpus.txt   # text used to train the tokenizer
│   ├── train.txt              # language-model training text
│   └── valid.txt              # validation text
├── parta/
│   ├── model.py               # Transformer used for training
│   ├── model_parta.py         # same architecture with weight loading (load_model / set_weights)
│   └── check.py               # compares model outputs against reference weights
├── partb/
│   ├── bpe_tokenizer.py       # BPE tokenizer (train / encode / decode / save / load)
│   ├── train_tokenizer.py     # CLI: train and save the tokenizer
│   └── evaluate_tokenizer.py  # CLI: compression ratio and OOV rate
├── partc/
│   ├── train_model.py         # CLI: train the language model
│   └── utils.py
├── model_format_checker.py    # checks the format of model outputs
├── run_parta.sh               # run the model verification
├── run_partb.sh               # train the tokenizer
└── run_partc.sh               # train the tokenizer (--train-tokenizer) or the model (--train-model)
```

## Architecture

### Tokenizer (BPE)

- Text is split on spaces, and each word is broken into characters with an end-of-word marker `<|w|>`.
- Training repeatedly merges the most frequent adjacent pair of symbols until the vocabulary reaches 6,000 tokens. Pair counts are updated incrementally, with an index from each pair to the words that contain it.
- Encoding replays the learned merges in the order they were learned. Characters never seen in training map to `<UNK>`.
- Special tokens: `<PAD>`=0, `<UNK>`=1, `<SOS>`=2, `<EOS>`=3.

### Language model

A decoder-only (GPT-style) Transformer. Each token only attends to itself and earlier tokens, and the model is trained to predict the next token.

| Setting | Value |
|---|---|
| Vocabulary size | 6,000 |
| Model width (`d_model`) | 1024 |
| Layers | 8 |
| Attention heads | 8 (128 dimensions each) |
| Feed-forward width | 4096 |
| Training context length | 256 tokens |
| Dropout | 0.3 |
| Parameters | about 113M |

Data flow:

```
token ids
  -> embedding table (6000 x 1024) + dropout
  -> 8 x Transformer block
  -> final LayerNorm
  -> output projection (1024 -> 6000)  ->  logits for the next token
```

Each Transformer block uses pre-normalisation and residual connections:

```
x = x + MultiHeadCausalAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

**Multi-head causal self-attention**

- One fused linear layer produces queries, keys and values, which are split into 8 heads.
- Rotary position embeddings (RoPE) are applied to queries and keys, not to values.
- LayerNorm is applied to queries, keys and values per head (query and key normalisation comes after RoPE).
- Attention is `softmax(Q·Kᵀ / √d_head + M) · V`, where `M` is the causal mask (0 for allowed positions, −∞ for future positions).
- The heads are concatenated and mixed by an output projection.
- An optional `tanh-clipped` mode soft-caps the scores with `tau · tanh(score / tau)`.

**Feed-forward block:** `Linear(1024 → 4096) → GELU → LayerNorm → Linear(4096 → 1024) → dropout`. GELU is the exact (erf) form.

**Training setup** (`partc/train_model.py`)

- Loss: cross-entropy over next tokens, ignoring padding.
- Optimiser: AdamW, learning rate 1e-4, weight decay 0.1 on weight matrices only (none on biases and norm parameters).
- Schedule: cosine annealing from 1e-4 down to 1e-5 over 30 epochs.
- Batches: 16 sequences of up to 256 tokens, taken from random windows of the training text.
- Mixed precision on GPU. The best checkpoint is chosen by validation loss.

## Setup

Requirements: Python 3, `torch`, `numpy`, `tqdm`.

```bash
pip install torch numpy tqdm
```

A GPU is strongly recommended for training the model (CUDA, or Apple MPS). Training also runs on CPU but is very slow. Run every command below from the repository root.

## How to run

### 1. Train the tokenizer

```bash
bash run_partc.sh --train-tokenizer
```

This trains a 6,000-token tokenizer on `data/tokenizer_corpus.txt` plus `data/train.txt` and saves it to `partb/final_tokenizer/`.

To train on the tokenizer corpus alone, with the vocabulary size of your choice:

```bash
python -m partb.train_tokenizer \
    --input_corpus_path ./data/tokenizer_corpus.txt \
    --output_tokenizer_path ./partb/final_tokenizer/ \
    --vocab_size 6000
```

### 2. Evaluate the tokenizer (optional)

```bash
python -m partb.evaluate_tokenizer \
    --input_corpus_path ./data/tokenizer_corpus.txt \
    --tokenizer_path ./partb/final_tokenizer/
```

This reports the compression ratio and the out-of-vocabulary rate.

### 3. Train the language model

```bash
bash run_partc.sh --train-model
```

or directly:

```bash
python -m partc.train_model \
    --train_path ./data/train.txt \
    --valid_path ./data/valid.txt \
    --tokenizer_path ./partb/final_tokenizer/ \
    --output_model_path ./partc/final_model/
```

The model is saved to `partc/final_model/`. Training prints train and validation loss each epoch. Perplexity is `exp(validation loss)`.

On a single free-tier GPU (Kaggle T4) the full 30 epochs take about an hour. The best validation perplexity in the reference run was about 62.6.

## Verifying the model (optional)

`parta/check.py` feeds a batch through the model and compares the logits with reference weights and outputs:

```bash
bash run_parta.sh
```

It downloads the reference test cases from Hugging Face on the first run, so it needs `git` and network access. `check.py` imports `load_model` from `parta/model.py`. That function lives in `parta/model_parta.py`, so to run the check, copy `parta/model_parta.py` over `parta/model.py` first, and restore the original afterwards before training.
