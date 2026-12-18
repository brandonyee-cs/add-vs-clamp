import torch
from safetensors.torch import load_file
from .common import local


class SAE:
    def __init__(self, folder="blocks.6.hook_resid_pre"):
        p = local("jbloom/GPT2-Small-SAEs-Reformatted") / folder / "sae_weights.safetensors"
        w = load_file(str(p))
        self.W_enc, self.b_enc, self.W_dec, self.b_dec = w["W_enc"], w["b_enc"], w["W_dec"], w["b_dec"]

    def encode(self, h):
        return torch.relu((h - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, a):
        return a @ self.W_dec + self.b_dec
