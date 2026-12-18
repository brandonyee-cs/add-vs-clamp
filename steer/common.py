import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json, platform, time
from pathlib import Path
import numpy as np
import torch
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REV = {
    "Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "openai-community/gpt2-medium": "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
    "openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "jbloom/GPT2-Small-SAEs-Reformatted": "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": "714eb0fa89d2f80546fda750413ed43d93601a13",
    "s-nlp/roberta-base-formality-ranker": "db9388f420a835ad49c45840adc9850a52240627",
    "cardiffnlp/tweet-topic-21-multi": "8b1867b06d8756ccc132f58b5a99666c22d1a4e7",
    "cardiffnlp/twitter-roberta-base-sentiment-latest": "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7",
    "stanfordnlp/sst2": "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
    "osyvokon/pavlick-formality-scores": "904009d6f19d0d4eabb8f1471a92d49c839920d5",
    "fancyzhx/ag_news": "eb185aade064a813bc0b7f42de02595523103ca4",
    "Salesforce/wikitext": "b08601e04326c79dfdd32d625aee71d232d685c3",
}
MODELS = {
    "qwen": {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "layer": 12},
    "qwen15": {"repo": "Qwen/Qwen2.5-1.5B-Instruct", "layer": 14},
    "gpt2m": {"repo": "openai-community/gpt2-medium", "layer": 12},
    "gpt2s": {"repo": "openai-community/gpt2", "layer": 5},
}
CONCEPTS = ["sentiment", "formality", "sports"]


def local(repo, dataset=False):
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    d = hub / ("datasets--" if dataset else "models--") / ""
    d = hub / (("datasets--" if dataset else "models--") + repo.replace("/", "--")) / "snapshots" / REV[repo]
    if not d.exists():
        raise FileNotFoundError(f"{repo}@{REV[repo]} is not in the local cache {d}")
    return d


def threads(n=None):
    n = n or int(os.environ.get("NTHREADS", "6"))
    torch.set_num_threads(n)
    return n


def hardware():
    cpu = ""
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "threads": torch.get_num_threads(), "torch": torch.__version__,
            "python": platform.python_version(), "platform": platform.platform()}


def load_lm(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    repo = MODELS[name]["repo"]
    p = local(repo)
    tok = AutoTokenizer.from_pretrained(p)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32)
    model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    return model, tok


def blocks(model):
    if hasattr(model, "transformer"):
        return model.transformer.h
    return model.model.layers


def position_ids(attn):
    return (attn.long().cumsum(-1) - 1).clamp(min=0)


def dump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
