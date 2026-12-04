# Transformer LM from Scratch

A GPT-style **decoder-only language model built from first principles in PyTorch** and trained on the seven Harry Potter books. The model is small (~5M parameters) so that every design choice could be tested in a **controlled experiment**: one change at a time, with the same seed, data order and step budget.

It covers the full stack: a byte-level **BPE tokenizer**, **attention variants (MHA / GQA / MQA / MLA)**, **rotary position embeddings**, the **Muon optimizer**, and **decoding with a KV cache and speculative sampling**. Everything is written from scratch, with no Hugging Face model or `generate()` code.

## Key results

Held-out perplexity on 30 sentences from unseen chapters (lower is better). Each row changes one thing.

| Experiment | Setting | Held-out PPL |
|---|---|---:|
| Baseline | MHA + sinusoidal, Adam, 500 steps | 242.4 |
| Attention-score scaling | 1/√d vs unscaled | 242.4 vs 242.2 |
| **Attention variant** (8 query heads) | MHA / GQA / **MQA** / MLA | 243.4 / 242.4 / **230.9** / 239.6 |
| **Positional encoding** (MQA) | sinusoidal → **RoPE** | 230.9 → **209.2** (−9.4%) |
| **Optimizer** (tuned LR, 400 steps) | SGD / RMSProp / AdamW / **Muon** | 957.9 / 170.6 / 169.6 / **120.7** |

- **The optimizer mattered most.** Muon beat tuned AdamW by **29%**, and the best setup (MQA + RoPE + Muon) halved the baseline's perplexity.
- **MQA used an 8× smaller KV cache than MHA** (1,024 vs 8,192 bytes/token) with no quality loss at this scale.
- **RoPE relies on its high-frequency bands.** Freezing the fastest half of the frequencies costs +37 PPL, while freezing the slowest half costs only +0.14.
- **The PyTorch rebuild matches the from-scratch version.** Rebuilt with `nn.TransformerEncoderLayer`, attention agrees with my implementation to a max error of **2.4 × 10⁻⁷**, and the training speed is the same.

**Decoding and inference** (on the Part-5 model):

| | Result |
|---|---|
| Closed-QA token-F1 | beam search **0.40** · greedy 0.30 · best sampling setting 0.17 |
| KV cache | logits identical to the full forward pass (max diff 2.9 × 10⁻⁶) with lower peak memory |
| Speculative sampling (bigram draft) | γ = 2: 37% acceptance, 0.58 target calls/token, ~1.2× faster than ordinary sampling. The output distribution matches the target (TV distance 0.017). |

## What's inside

```
├── notebooks/
│   ├── 01_train_transformer_lm.ipynb        # Parts 0–5: tokenizer → model → attention → RoPE → optimizers → PyTorch rebuild
│   └── 02_decoding_and_fast_inference.ipynb # sampling, beam search, KV cache, speculative decoding
├── bpe_tokenizer.py     # byte-level BPE (train / encode / decode / save / load)
├── attention.py         # causal self-attention: MHA / GQA / MQA + optional RoPE
├── rope.py              # rotary positional embeddings
├── model_arch.py        # decoder-only LM (sinusoidal or RoPE, pre/post-norm, tied head)
├── model_builtin.py     # same LM built from nn.TransformerEncoderLayer
├── optim_muon.py        # Muon optimizer (Newton–Schulz orthogonalisation)
├── decoding.py          # greedy / temperature / top-k / top-p, beam search, KV cache, speculative sampling
├── variants/            # attention + model used for the MHA/GQA/MQA/MLA comparison (includes MLA)
├── utils.py             # corpus loading, held-out split, perplexity, run saving
├── download_data.py     # prepares the corpus as chapter-normalised text files
└── results/             # config + metrics for every experiment (part1–part5, decoding)
```

### Highlights of the implementation
- **BPE tokenizer:** regex pre-tokenisation and byte-level fallback. Pair counts are updated incrementally, only for the words each merge touches, which makes training fast.
- **Grouped-query attention:** a single module that covers MHA, GQA and MQA through `n_kv_heads`. A separate **Multi-Head Latent Attention** path compresses K/V into a 64-dim latent.
- **RoPE:** split-half `rotate_half` convention with a unit test of the relative-position property.
- **Muon:** quintic Newton–Schulz iteration on 2D hidden matrices, paired with AdamW for embeddings, the head and 1D parameters.
- **KV cache for `nn.TransformerEncoderLayer`:** the layer has no cache, so the wrapper reuses the layer's own weights to attend one token at a time against stored keys and values.
- **Exact speculative sampling:** accept/reject with residual resampling (Leviathan et al., 2023), checked against the exact target distribution.

## Getting started

```bash
git clone https://github.com/AshishKharat-04/transformer-lm-from-scratch.git
cd transformer-lm-from-scratch
pip install -r requirements.txt
```

**Data.** The book text is not included (copyright). Put the seven books as plain-text files in `data/source/`, with the title in each filename (e.g. `Harry Potter and the Sorcerers Stone.txt`), then run:

```bash
python download_data.py --use-existing-source     # writes data/raw/book1.txt ... book7.txt
```

Then open `notebooks/01_train_transformer_lm.ipynb` and run all cells. Set `SMOKE_TEST = True` in the setup cell for a quick end-to-end check with a tiny model. Notebook 02 loads the Part-5 checkpoint from `results/part5/model.pt`, which notebook 01 writes. The KV-cache memory benchmark in notebook 02 needs a CUDA GPU.

All reported numbers come from one NVIDIA RTX 3050 (6 GB) laptop GPU, with ~70 s per 500-step training run.

## Notes and limitations
- These are single-seed runs on a 30-sentence held-out set, so differences of a few percent are within noise.
- The models are deliberately tiny (~5M parameters, ≤500 steps). The results show the relative effect of each design choice, not the quality of a production LM.

## References
- Vaswani et al., *Attention Is All You Need* (2017)
- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need* (MQA, 2019) · Ainslie et al., *GQA* (2023) · DeepSeek-AI, *DeepSeek-V2* (MLA, 2024)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)
- Jordan et al., *Muon: An optimizer for hidden layers in neural networks* (2024)
- Holtzman et al., *The Curious Case of Neural Text Degeneration* (top-p, 2020)
- Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2023)
