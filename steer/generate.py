import torch
from .common import position_ids
from .hooks import steering

CHAT = "Continue this text: {}"


def wrap(tok, prompt, chat):
    if not chat:
        return prompt
    return tok.apply_chat_template([{"role": "user", "content": CHAT.format(prompt)}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts, edit=None, layer=None, max_new=32, sample=False, seed=0, bs=32, chat=False):
    outs = []
    for b in range(0, len(prompts), bs):
        texts = [wrap(tok, p, chat) for p in prompts[b:b + bs]]
        enc = tok(texts, return_tensors="pt", padding=True)
        ids = torch.arange(b, b + len(texts))
        if edit is not None:
            edit.set_batch(enc["attention_mask"], ids)
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        if sample:
            torch.manual_seed(seed * 100003 + b)
            kw.update(do_sample=True, temperature=0.7, top_p=0.95, top_k=None)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with steering(model, layer, edit):
            g = model.generate(**enc, **kw)
        new = g[:, enc["input_ids"].shape[1]:]
        outs += [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]
    return outs
