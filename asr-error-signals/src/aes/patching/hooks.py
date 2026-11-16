"""Forward hooks for caching and patching Whisper decoder components.

Components (each is what the block adds to the residual stream):
  self   decoder.layers[l].self_attn     first element of the returned tuple
  cross  decoder.layers[l].encoder_attn  first element of the returned tuple
  ffn    decoder.layers[l].fc2           output tensor
Heads: forward pre-hook on decoder.layers[l].encoder_attn.out_proj (its input is the
concatenation of per-head outputs, so head h is the slice [h*dh, (h+1)*dh)).
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager

import torch

COMPONENTS = ("self", "cross", "ffn")


def _module(model, comp: str, layer: int):
    L = model.model.decoder.layers[layer]
    return {"self": L.self_attn, "cross": L.encoder_attn, "ffn": L.fc2, "heads": L.encoder_attn.out_proj}[comp]


class PatchSpec:
    """Collects per-row replacements: (comp, layer) -> rows, positions, vectors [n, d]
    and head replacements: layer -> rows, positions, head ids, vectors [n, dh]."""

    def __init__(self):
        self.comp = defaultdict(lambda: ([], [], []))
        self.heads = defaultdict(lambda: ([], [], [], []))

    def add(self, row: int, comp: str, layer: int, positions, vectors: torch.Tensor):
        r, p, v = self.comp[(comp, layer)]
        for k, pos in enumerate(positions):
            r.append(row)
            p.append(int(pos))
            v.append(vectors[k])

    def add_head(self, row: int, layer: int, pos: int, head: int, vec: torch.Tensor):
        r, p, h, v = self.heads[layer]
        r.append(row)
        p.append(pos)
        h.append(head)
        v.append(vec)


def _replace(out: torch.Tensor, rows, pos, vecs) -> torch.Tensor:
    out = out.clone()
    out[rows, pos] = vecs.to(out.dtype)
    return out


@contextmanager
def patched(model, spec: PatchSpec, head_dim: int | None = None):
    handles = []
    dev = next(model.parameters()).device
    try:
        for (comp, layer), (r, p, v) in spec.comp.items():
            rows = torch.tensor(r, device=dev)
            pos = torch.tensor(p, device=dev)
            vecs = torch.stack(v).to(dev)

            if comp == "ffn":
                def hook(mod, inp, out, rows=rows, pos=pos, vecs=vecs):
                    return _replace(out, rows, pos, vecs)
            else:
                def hook(mod, inp, out, rows=rows, pos=pos, vecs=vecs):
                    return (_replace(out[0], rows, pos, vecs),) + tuple(out[1:])
            handles.append(_module(model, comp, layer).register_forward_hook(hook))
        for layer, (r, p, h, v) in spec.heads.items():
            assert head_dim is not None
            rows = torch.tensor(r, device=dev)
            pos = torch.tensor(p, device=dev)
            heads = torch.tensor(h, device=dev)
            vecs = torch.stack(v).to(dev)
            cols = heads[:, None] * head_dim + torch.arange(head_dim, device=dev)[None]

            def pre_hook(mod, args, rows=rows, pos=pos, cols=cols, vecs=vecs):
                x = args[0].clone()
                x[rows[:, None], pos[:, None], cols] = vecs.to(x.dtype)
                return (x,) + tuple(args[1:])
            handles.append(_module(model, "heads", layer).register_forward_pre_hook(pre_hook))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def caching(model, rows: list[int], n_layers: int, heads: bool = False):
    """Cache component outputs for the given batch rows: cache[(comp, layer)][row] -> [T, d]."""
    cache: dict = {}
    handles = []
    try:
        for layer in range(n_layers):
            for comp in COMPONENTS:
                def hook(mod, inp, out, comp=comp, layer=layer):
                    t = out if comp == "ffn" else out[0]
                    cache[(comp, layer)] = {r: t[r].detach().clone() for r in rows}
                handles.append(_module(model, comp, layer).register_forward_hook(hook))
            if heads:
                def pre_hook(mod, args, layer=layer):
                    cache[("heads_in", layer)] = {r: args[0][r].detach().clone() for r in rows}
                handles.append(_module(model, "heads", layer).register_forward_pre_hook(pre_hook))
        yield cache
    finally:
        for h in handles:
            h.remove()


def n_hooks(model) -> int:
    """Number of hooks currently registered on decoder layers (E4 leak check)."""
    n = 0
    for L in model.model.decoder.layers:
        for m in (L.self_attn, L.encoder_attn, L.fc2, L.encoder_attn.out_proj):
            n += len(m._forward_hooks) + len(m._forward_pre_hooks)
    return n
