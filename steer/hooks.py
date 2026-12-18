import torch
from contextlib import contextmanager
from .common import blocks


class Edit:
    """Residual-stream edit at the output of one block.
    kind: add | clamp | sae_add | sae_clamp. level is in units of sigma (CAA) or of the feature std (SAE).
    prompt_levels: optional tensor [N] of per-prompt strengths indexed by global prompt id (add only)."""

    def __init__(self, kind, u=None, mu=None, sigma=None, level=0.0, prompt_levels=None, sae=None, feat=None, feat_std=None, Q=None):
        self.kind, self.level, self.prompt_levels = kind, level, prompt_levels
        self.u, self.mu, self.sigma = u, mu, sigma
        self.sae, self.feat, self.feat_std, self.Q = sae, feat, feat_std, Q
        self.batch_ids = None
        self.prefill_mask = None

    def set_batch(self, attn_mask, ids=None):
        m = attn_mask.clone().float()
        first = attn_mask.float().argmax(1)
        m[torch.arange(m.shape[0]), first] = 0.0
        self.prefill_mask = m
        self.batch_ids = ids

    def _levels(self, B, device):
        if self.prompt_levels is not None:
            return self.prompt_levels[self.batch_ids].to(device).view(B, 1)
        return torch.full((B, 1), float(self.level), device=device)

    def apply(self, h):
        B, T, d = h.shape
        m = self.prefill_mask if T > 1 else torch.ones(B, 1, device=h.device)
        if m.shape[0] != B or (T > 1 and m.shape[1] != T):
            raise RuntimeError("edit mask shape does not match hidden state")
        lv = self._levels(B, h.device)
        if self.kind == "add":
            delta = (lv * self.sigma)[..., None] * self.u * m[..., None]
        elif self.kind == "clamp":
            p = (h - self.mu) @ self.u
            delta = (lv * self.sigma - p)[..., None] * self.u * m[..., None]
        elif self.kind == "subclamp":
            cstar = (lv * self.sigma)[..., None] * (self.Q.T @ self.u)
            coords = (h - self.mu) @ self.Q
            delta = (cstar - coords) @ self.Q.T * m[..., None]
        elif self.kind in ("sae_add", "sae_clamp"):
            d_f = self.sae.W_dec[self.feat]
            if self.kind == "sae_add":
                delta = (lv * self.feat_std)[..., None] * d_f * m[..., None]
            else:
                a_f = torch.relu((h - self.sae.b_dec) @ self.sae.W_enc[:, self.feat] + self.sae.b_enc[self.feat])
                delta = (lv * self.feat_std - a_f)[..., None] * d_f * m[..., None]
        else:
            raise ValueError(self.kind)
        return h + delta

    def hook(self, module, args, out):
        tup = isinstance(out, tuple)
        h = out[0] if tup else out
        h2 = self.apply(h)
        return (h2,) + tuple(out[1:]) if tup else h2


@contextmanager
def steering(model, layer, edit):
    if edit is None:
        yield
        return
    handle = blocks(model)[layer].register_forward_hook(edit.hook)
    try:
        yield
    finally:
        handle.remove()
