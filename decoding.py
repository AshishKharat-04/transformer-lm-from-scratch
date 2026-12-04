"""Decoding and fast inference, implemented from scratch for a decoder-only LM.

Only tensor ops and torch.softmax / topk / sort / multinomial are used (no HF generate()).
Model contract: model(idx: LongTensor[B, T]) -> logits [B, T, V]. Token ids are plain
lists of ints, and generated ids exclude the prefix.

Contents: next_token_logits, prepare_prefix, filtered_probs (temperature / top-k / top-p),
generate (greedy / sampling), beam_search, CachedLM (KV cache for an
nn.TransformerEncoderLayer stack), BigramDraft and speculative_sample.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# private helpers: device lookup, id normalisation, generator-aware sampling
def _device(model):
    try: return next(model.parameters()).device
    except (StopIteration, AttributeError): return torch.device("cpu")


def _ids(x):
    return [int(t) for t in (x.tolist() if torch.is_tensor(x) else x)]


def _sample(probs, generator=None):
    dev = generator.device if generator is not None else probs.device
    return int(torch.multinomial(probs.to(dev, torch.float), 1, generator=generator))


def _uniform(generator=None):
    dev = generator.device if generator is not None else "cpu"
    return float(torch.rand((), generator=generator, device=dev))


# --- 1.1 ---
@torch.no_grad()
def next_token_logits(model, prefix_ids):
    """Raw next-token logits, shape [V], for a single unpadded prefix (list[int] or 1-D tensor)."""
    # one forward pass on [1, T], keep the last position
    x = torch.tensor(_ids(prefix_ids), dtype=torch.long, device=_device(model)).unsqueeze(0)
    return model(x)[0, -1]


def prepare_prefix(prefix_ids, max_new_tokens, context_limit, overflow_policy="reject"):
    """Return a prefix with len(prefix) + max_new_tokens <= context_limit.
    overflow_policy: "reject" (raise ValueError) or "left_truncate". Never reset/wrap positions."""
    # reserve room for the output first, whatever is left is the prefix budget
    ids = _ids(prefix_ids)
    budget = context_limit - max_new_tokens
    if max_new_tokens < 0 or budget < 1:
        raise ValueError(f"no room for a prefix: context_limit={context_limit}, max_new_tokens={max_new_tokens}")
    if len(ids) <= budget: return ids
    if overflow_policy == "reject":
        raise ValueError(f"prefix has {len(ids)} tokens but only {budget} fit")
    if overflow_policy == "left_truncate": return ids[-budget:]
    raise ValueError(f"unknown overflow_policy {overflow_policy!r}")


# --- 1.2 ---
def filtered_probs(logits, temperature=1.0, top_k=None, top_p=1.0):
    """softmax(logits / T), then top-k and/or top-p (keep the smallest prefix whose cumulative
    probability >= p, INCLUDING the crossing token), renormalised. Raise ValueError for
    T <= 0, k < 1 or p outside (0, 1]. top_k=None and top_p=1.0 => unrestricted."""
    if temperature <= 0: raise ValueError("temperature must be > 0")
    if top_k is not None and top_k < 1: raise ValueError("top_k must be >= 1")
    if not 0 < top_p <= 1: raise ValueError("top_p must be in (0, 1]")

    probs = torch.softmax(logits.double() / temperature, dim=-1)   # float64 avoids cumsum edge errors
    if top_k is not None and top_k < probs.numel():
        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep[torch.topk(probs, top_k).indices] = True
        probs = torch.where(keep, probs, 0.0)
        probs = probs / probs.sum()
    if top_p < 1.0:
        # keep a token if the mass BEFORE it is still < p -> includes the crossing token
        sp, si = torch.sort(probs, descending=True, stable=True)
        keep = torch.zeros_like(probs, dtype=torch.bool)
        keep[si[(sp.cumsum(0) - sp) < top_p]] = True
        probs = torch.where(keep, probs, 0.0)
    return (probs / probs.sum()).float()


@torch.no_grad()
def generate(model, prefix_ids, max_new_tokens, *, strategy="greedy", eos_id=None,
             temperature=1.0, top_k=None, top_p=1.0, generator=None):
    """strategy in {"greedy", "sample"}. Greedy ties -> lowest token id.
    Returns (new_ids: list[int], trace: dict with "token_probs" (list[float]) and
    "stop_reason" in {"eos", "max_new_tokens"}). Sampling must use `generator`."""
    if strategy not in ("greedy", "sample"): raise ValueError(f"unknown strategy {strategy!r}")
    ids, new, token_probs, stop = _ids(prefix_ids), [], [], "max_new_tokens"
    for _ in range(max_new_tokens):
        logits = next_token_logits(model, ids + new)
        if strategy == "greedy":
            probs = torch.softmax(logits.float(), dim=-1)
            tok = int((logits == logits.max()).nonzero()[0])   # first max = lowest id on ties
        else:
            probs = filtered_probs(logits, temperature, top_k, top_p)
            tok = _sample(probs, generator)
        new.append(tok); token_probs.append(float(probs[tok]))
        if eos_id is not None and tok == eos_id: stop = "eos"; break
    return new, {"token_probs": token_probs, "stop_reason": stop}


# --- 1.3 ---
@torch.no_grad()
def beam_search(model, prefix_ids, max_new_tokens, beam_width=4, length_penalty=0.0, eos_id=None):
    """Return the best continuation and candidate records from basic beam search.

    Rank children and final candidates by cumulative log-probability. Admit only the
    top beam_width children; move admitted EOS children to the finished list.
    Required calls use length_penalty=0.0; nonzero values are an optional extension.
    Each record contains ids, raw_logprob, score and finished; score equals raw_logprob
    in the required basic implementation. Returned token IDs exclude the prompt.
    """
    ids = _ids(prefix_ids)
    beams, finished = [([], 0.0)], []
    for _ in range(max_new_tokens):
        # per-beam top-k is enough to contain the global top-k children
        children = []
        for seq, lp in beams:
            logp = torch.log_softmax(next_token_logits(model, ids + seq).double(), dim=-1)
            top = torch.topk(logp, min(beam_width, logp.numel()))
            children += [(seq + [int(t)], lp + float(v)) for v, t in zip(top.values, top.indices)]
        children.sort(key=lambda c: (-c[1], c[0]))   # best raw log-prob first, ties -> lower ids
        beams = []
        for seq, lp in children[:beam_width]:
            (finished if eos_id is not None and seq[-1] == eos_id else beams).append((seq, lp))
        if not beams: break

    def score(seq, lp): return lp if length_penalty == 0 else lp / ((5 + len(seq)) / 6) ** length_penalty   # GNMT length penalty
    records = [{"ids": s, "raw_logprob": lp, "score": score(s, lp), "finished": done}
               for group, done in ((finished, True), (beams, False)) for s, lp in group]
    records.sort(key=lambda r: (-r["score"], r["ids"]))
    return records[0]["ids"], records


# --- 1.5 ---
class CachedLM(nn.Module):
    """Incremental-inference wrapper around a TRAINED notebook 01 BuiltinDecoderLM
    (tok_emb, pos_emb, encoder.layers[i] = nn.TransformerEncoderLayer, ln_f, head).
    Re-use its weights (split self_attn.in_proj_weight / in_proj_bias into Q, K, V); do not train."""

    def __init__(self, trained_builtin_model):
        super().__init__()
        # references only -> same trained tensors, nothing copied or re-initialised
        m = trained_builtin_model
        self.tok_emb, self.ln_f, self.head = m.tok_emb, m.ln_f, m.head
        self.layers, self.final_norm = m.encoder.layers, m.encoder.norm
        self.register_buffer("pos_emb", m.pos_emb, persistent=False)
        self.max_seq_len = m.pos_emb.shape[0]
        self.emb_scale = getattr(m, "emb_scale", 1.0)   # the Part-5 model used sqrt(d_model); standard models -> 1

    def _attend(self, layer, x, past):
        # split packed in_proj into Q/K/V, append new K/V to the cache, causal mask with offset
        attn = layer.self_attn
        B, T, d = x.shape
        H = attn.num_heads; D = d // H
        q, k, v = (t.view(B, T, H, D).transpose(1, 2)
                   for t in F.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1))
        if past is not None: k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        S = k.shape[2]
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)   # query i sees keys <= S_past + i
        att = ((q @ k.transpose(-2, -1)) / math.sqrt(D)).masked_fill(~mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(B, T, d)
        return attn.out_proj(out), (k, v)

    @staticmethod
    def _ff(layer, x):
        return layer.linear2(layer.activation(layer.linear1(x)))

    def forward(self, input_ids, past_key_values=None):
        """input_ids [B, T_new]; past_key_values: None or list of (K, V) per layer, each
        [B, H, S_past, D]. Returns (logits [B, T_new, V], new_past_key_values).
        Positions continue at S_past; raise ValueError if S_past + T_new exceeds the context."""
        T = input_ids.shape[1]
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        if past_len + T > self.max_seq_len:
            raise ValueError(f"S_past + T_new = {past_len + T} exceeds context {self.max_seq_len}")
        # absolute positions continue from the cache length
        x = self.tok_emb(input_ids) * self.emb_scale + self.pos_emb[past_len:past_len + T].unsqueeze(0)
        new_past = []
        for i, layer in enumerate(self.layers):
            past = past_key_values[i] if past_key_values else None
            if layer.norm_first:
                a, kv = self._attend(layer, layer.norm1(x), past); x = x + a
                x = x + self._ff(layer, layer.norm2(x))
            else:   # post-norm, matches the Part-5 model (norm_first=False)
                a, kv = self._attend(layer, x, past); x = layer.norm1(x + a)
                x = layer.norm2(x + self._ff(layer, x))
            new_past.append(kv)
        if self.final_norm is not None: x = self.final_norm(x)
        return self.head(self.ln_f(x)), new_past

    @staticmethod
    def cache_nbytes(past_key_values):
        if not past_key_values: return 0
        return sum(t.numel() * t.element_size() for kv in past_key_values for t in kv)


# --- 1.6 ---
class BigramDraft:
    """Add-one-smoothed bigram draft model over the target vocabulary (sparse counts)."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.counts = {}          # prev_id -> {next_id: count}
        self.row_totals = {}

    def fit(self, training_token_ids):
        # sparse pair counts + per-row totals (fresh fit each call)
        ids = _ids(training_token_ids)
        self.counts, self.row_totals = {}, {}
        for a, b in zip(ids, ids[1:]):
            row = self.counts.setdefault(a, {})
            row[b] = row.get(b, 0) + 1
            self.row_totals[a] = self.row_totals.get(a, 0) + 1
        return self

    def next_probs(self, prefix_ids):
        """Probability vector [V] (float tensor) for the token after prefix_ids[-1]."""
        # (count + 1) / (row_total + V); empty prefix -> uniform
        probs = torch.ones(self.vocab_size)
        if len(prefix_ids) == 0: return probs / self.vocab_size
        prev = int(prefix_ids[-1])
        row = self.counts.get(prev, {})
        if row: probs[torch.tensor(list(row.keys()))] += torch.tensor(list(row.values()), dtype=torch.float)
        return probs / (self.vocab_size + self.row_totals.get(prev, 0))


@torch.no_grad()
def speculative_sample(target, draft, prefix_ids, max_new_tokens, gamma=4, eos_id=None, generator=None):
    """Exact speculative sampling (Leviathan et al., 2023) at T = 1.
    `draft` exposes next_probs(prefix_ids) -> [V]; `target` follows the model contract and
    must score each proposed block in ONE forward pass.
    Returns (new_ids: list[int], stats: dict with integer keys
    "proposed", "accepted", "target_calls", "blocks")."""
    if gamma < 1: raise ValueError("gamma must be >= 1")
    ids, new = _ids(prefix_ids), []
    stats = {"proposed": 0, "accepted": 0, "target_calls": 0, "blocks": 0}
    dev = _device(target)
    while len(new) < max_new_tokens:
        ctx, g = ids + new, min(gamma, max_new_tokens - len(new))
        # 1) draft proposes g tokens autoregressively
        drafted, qs = [], []
        for _ in range(g):
            q = draft.next_probs(ctx + drafted).double().cpu(); q = q / q.sum()
            drafted.append(_sample(q, generator)); qs.append(q)
        # 2) one target pass scores the whole block; row i -> dist for drafted[i], last row -> bonus
        logits = target(torch.tensor([ctx + drafted], dtype=torch.long, device=dev))[0, len(ctx) - 1:]
        p = torch.softmax(logits.double(), dim=-1).cpu()
        stats["proposed"] += g; stats["target_calls"] += 1; stats["blocks"] += 1
        # 3) accept with prob min(1, p/q); on reject resample from norm(max(0, p - q)) and stop the block
        done = False
        for i, t in enumerate(drafted):
            if _uniform(generator) < float(p[i, t] / qs[i][t]):
                new.append(t); stats["accepted"] += 1
                if eos_id is not None and t == eos_id: done = True; break
            else:
                resid = (p[i] - qs[i]).clamp(min=0)
                resid = resid / resid.sum() if resid.sum() > 0 else p[i]
                tok = _sample(resid, generator); new.append(tok)
                done = eos_id is not None and tok == eos_id
                break
        else:
            # all g accepted -> bonus token from the target's last row (if budget allows)
            if len(new) < max_new_tokens:
                tok = _sample(p[g], generator); new.append(tok)
                done = eos_id is not None and tok == eos_id
        if done: break
    return new, stats
