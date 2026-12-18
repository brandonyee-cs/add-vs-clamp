import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from steer.common import local

REPOS = {
    "sentiment": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "formality": "s-nlp/roberta-base-formality-ranker",
    "sports": "cardiffnlp/tweet-topic-21-multi",
    "sentiment_x": "cardiffnlp/twitter-roberta-base-sentiment-latest",
}


class Judge:
    def __init__(self, name):
        self.name = name
        p = local(REPOS[name])
        self.tok = AutoTokenizer.from_pretrained(p)
        self.m = AutoModelForSequenceClassification.from_pretrained(p).eval()
        lab = {int(k): v for k, v in self.m.config.id2label.items()}
        self.lab = lab
        if name == "sports":
            self.idx = [k for k, v in lab.items() if v == "sports"][0]
        if name == "sentiment_x":
            self.ineg = [k for k, v in lab.items() if v.lower() == "negative"][0]
            self.ipos = [k for k, v in lab.items() if v.lower() == "positive"][0]

    @torch.no_grad()
    def __call__(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            enc = self.tok([t if t else "." for t in texts[i:i + bs]], return_tensors="pt", padding=True, truncation=True, max_length=128)
            lg = self.m(**enc).logits
            if self.name == "sentiment":
                q = lg.softmax(-1)[:, 1]
            elif self.name == "formality":
                q = lg.softmax(-1)[:, 1]
            elif self.name == "sports":
                q = lg.sigmoid()[:, self.idx]
            else:
                pr = lg.softmax(-1)
                q = (pr[:, self.ipos] - pr[:, self.ineg] + 1) / 2
            out.append(q.numpy())
        return np.concatenate(out)


def logit_scale(q, lo=0.01, hi=0.99):
    q = np.clip(q, lo, hi)
    return np.log(q / (1 - q))
