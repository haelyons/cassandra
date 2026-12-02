"""OneRec-8B-Pro on the machine's GPU: how likely it finds a text, and what its MLP neurons do while it reads.

A neuron is one of the 12288 inputs to a layer's down_proj: silu(gate_proj(x)) * up_proj(x).
"""

import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "OpenOneRec/OneRec-8B-pro"


def load(name=MODEL, attention="sdpa"):
    """The tokenizer and the model; attention "eager" computes the attention weights, which "sdpa" never forms."""
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda", attn_implementation=attention).eval()
    return tok, model


def embeddings(name=MODEL):
    """The input embedding matrix alone (vocab x 4096), read from the checkpoint without the rest of the model."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    key = "model.embed_tokens.weight"
    index = json.load(open(hf_hub_download(name, "model.safetensors.index.json")))
    with safe_open(hf_hub_download(name, index["weight_map"][key]), "pt") as f:
        return f.get_tensor(key)


def chat(tok, user, system=None):
    """`user`, after `system` if given, as the model's chat template puts them, ready for the answer, not thinking."""
    turns = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=user)]
    return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def ids(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def padded(rows, pad, left=False):
    """Ids and mask for lists of ids, padded on the right, or on the left so that every row ends at -1."""
    n = max(map(len, rows))
    fill = lambda r, v: [v] * (n - len(r)) + r if left else r + [v] * (n - len(r))
    return torch.tensor([fill(r, pad) for r in rows]).cuda(), torch.tensor([fill([1] * len(r), 0) for r in rows]).cuda()


@torch.no_grad()
def logprob(tok, model, prompts, continuations, batch=16):
    """Sum of log p(continuation token | all before it), for each prompt and its continuation."""
    rows = [(ids(tok, p), ids(tok, c)) for p, c in zip(prompts, continuations)]
    out = np.zeros(len(rows))
    order = np.argsort([len(p) + len(c) for p, c in rows])
    for k in range(0, len(rows), batch):
        idx = order[k : k + batch]
        x, mask = padded([rows[i][0] + rows[i][1] for i in idx], tok.pad_token_id)
        h = model.model(input_ids=x, attention_mask=mask).last_hidden_state
        for j, i in enumerate(idx):
            p, c = rows[i]
            # Only the continuation's positions go through the 176k-wide head: all of them would not fit.
            lp = torch.log_softmax(model.lm_head(h[j, len(p) - 1 : len(p) + len(c) - 1]).float(), -1)
            out[i] = lp.gather(1, torch.tensor(c).cuda()[:, None]).sum().item()
    return out


class Edit:
    """Within `with`, each layer in `add` has the vector given added to its neurons at the last position of every row."""

    def __init__(self, model, add):
        self.model, self.add = model, add

    def __enter__(self):
        def hook(v):
            def edit(mod, args):
                x = args[0].clone()
                x[:, -1] += v.to(x.dtype)
                return (x,)
            return edit

        self.handles = [self.model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(v)) for l, v in self.add.items()]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


class Scale:
    """Within `with`, one neuron's activation is multiplied by `factor` at the positions `where` (a slice of
    the sequence) of every row."""

    def __init__(self, model, layer, neuron, factor, where):
        self.model, self.layer, self.neuron, self.factor, self.where = model, layer, neuron, factor, where

    def __enter__(self):
        def scale(mod, args):
            x = args[0].clone()
            x[:, self.where, self.neuron] *= self.factor
            return (x,)

        self.handle = self.model.model.layers[self.layer].mlp.down_proj.register_forward_pre_hook(scale)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


class Units:
    """Runs the model and keeps each unit's activation (cassandra/units.py) at every position."""

    def __init__(self, model, units):
        self.model, self.units = model, units
        self.by = {}
        for i, u in enumerate(units):
            self.by.setdefault(u.layer, []).append(i)
        self.w = {l: torch.as_tensor(np.stack([units[i].vector() for i in ix], 1)).to(model.device, model.dtype) for l, ix in self.by.items()}

    @torch.no_grad()
    def __call__(self, x, mask, **kw):
        """The model's output and (rows, positions, units) float32 activations."""
        kept = {}

        def hook(l):
            def keep(mod, args):
                kept[l] = (args[0] @ self.w[l]).float()
            return keep

        handles = [self.model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l)) for l in self.by]
        try:
            out = self.model(input_ids=x, attention_mask=mask, **kw)
        finally:
            for h in handles:
                h.remove()
        acts = torch.zeros(*x.shape, len(self.units), device=x.device)
        for l, ix in self.by.items():
            acts[:, :, ix] = kept[l]
        return out, acts


class Neurons:
    """Runs the model and keeps the neurons of `layers` at given positions of each row."""

    def __init__(self, model, layers):
        self.model, self.layers = model, layers

    @torch.no_grad()
    def __call__(self, x, mask, where, **kw):
        """`where` (rows, k) are positions in `x`. Returns the model's output and, by layer, (rows, k, 12288) float16."""
        kept, rows = {}, torch.arange(len(x), device=x.device)[:, None]

        def hook(l):
            def keep(mod, args):
                kept[l] = args[0][rows, where].to(torch.float16)
            return keep

        handles = [self.model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l)) for l in self.layers]
        try:
            out = self.model(input_ids=x, attention_mask=mask, **kw)
        finally:
            for h in handles:
                h.remove()
        return out, kept
