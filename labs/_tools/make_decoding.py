"""Write the supplied decoding runs of Lab 4.1 (data/runs/d4_1_decoding.json) by running the small
instruction-tuned model in this process: determinism (one prompt alone and in a padded batch, a
seed repeated) and constrained decoding (a pattern name for 50 customer queries, with and without
a mask that allows only the eight pattern names). The course author runs it once per edition; it
loads one model (about 1 GB) and takes a few minutes on a laptop processor.

    uv run python _tools/make_decoding.py      (from labs/)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))

import torch  # noqa: E402

import cooperative as U  # noqa: E402
import llm_tasks as T  # noqa: E402

SOURCE = "run in process with the Transformers library on a laptop processor, " + time.strftime("%Y-%m-%d")
torch.set_num_threads(6)
tok, model = U._load(U.LLM_INSTRUCT)
torch.set_grad_enabled(False)
T0 = time.time()


def stage(name):
    print(f"[{time.time() - T0:6.0f} s] {name}", flush=True)


def ids_of(messages):
    return tok(U.render(messages), return_tensors="pt").input_ids


def greedy(input_ids, attention_mask=None, n=24):
    out = model.generate(input_ids, attention_mask=attention_mask, do_sample=False, max_new_tokens=n,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id, temperature=None, top_p=None,
                         top_k=None, return_dict_in_generate=True, output_logits=True)
    return out


# 1 · Determinism ----------------------------------------------------------------------------------
products = T.products()[:8]
msgs = [T.description_messages(p) for p in products]
alone = []
for m in msgs:
    ids = ids_of(m)
    o = greedy(ids)
    new = o.sequences[0, ids.shape[1]:]
    alone.append({"text": tok.decode(new, skip_special_tokens=True).strip(), "first_logits": o.logits[0][0].clone()})
    stage(f"alone {len(alone)}")

tok.padding_side = "left"
batch = tok([U.render(m) for m in msgs], return_tensors="pt", padding=True)
ob = greedy(batch.input_ids, batch.attention_mask)
stage("batch")
greedy_rows = []
for i, p in enumerate(products):
    new = ob.sequences[i, batch.input_ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    diff = float((ob.logits[0][i] - alone[i]["first_logits"]).abs().max())
    greedy_rows.append({"case": p["id"], "alone": alone[i]["text"], "batched": text, "same": text == alone[i]["text"],
                        "max_abs_score_difference_first_token": diff})
tok.padding_side = "right"


def sample(m, seed, t=0.7):
    torch.manual_seed(seed)
    ids = ids_of(m)
    o = model.generate(ids, do_sample=True, temperature=t, top_p=1.0, top_k=0, max_new_tokens=48,
                       pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()


seeded = {"case": products[0]["id"], "temperature": 0.7,
          "seed_7_first_run": sample(msgs[0], 7), "seed_7_second_run": sample(msgs[0], 7), "seed_8": sample(msgs[0], 8)}

# 2 · Constrained decoding -------------------------------------------------------------------------
LABELS = U.CLASSES
ASK = ('A customer of a crafts shop wrote: "{q}"\nWhich pattern does the customer want? '
       "Answer with one word from this list: " + ", ".join(LABELS) + ".")
desc = {d["id"]: d for d in U.descriptions()}
seqs = {lab: tok.encode(lab, add_special_tokens=False) for lab in LABELS}
first = {lab: s[0] for lab, s in seqs.items()}
assert len(set(first.values())) == len(LABELS), "each pattern name must start with its own token"


def allowed_next(prefix):
    """Token ids that keep the reply a prefix of one of the pattern names; None when a name is complete."""
    nxt = {s[len(prefix)] for s in seqs.values() if len(s) > len(prefix) and s[:len(prefix)] == prefix}
    return nxt or None


rows = []
for q in U.queries():
    gold = {desc[r]["pattern"] for r in q["relevant"]}
    assert len(gold) == 1
    gold = gold.pop()
    m = [{"role": "user", "content": ASK.format(q=q["text"])}]
    ids = ids_of(m)
    o = greedy(ids, n=8)
    free = tok.decode(o.sequences[0, ids.shape[1]:], skip_special_tokens=True).strip()
    word = free.lower().strip(" .\"'")
    logits0 = o.logits[0][0].float()
    p0 = torch.softmax(logits0, 0)
    allowed0 = list(first.values())
    mass = float(p0[allowed0].sum())
    top = torch.topk(logits0, 12).indices.tolist()
    keep = list(dict.fromkeys(top + allowed0))
    # the constrained reply: at each step the scores of every token outside the allowed set are -inf
    prefix, cur = [], ids
    while True:
        nxt = allowed_next(prefix)
        if nxt is None:
            break
        scores = model(cur).logits[0, -1]
        masked = torch.full_like(scores, float("-inf"))
        idx = torch.tensor(sorted(nxt))
        masked[idx] = scores[idx]
        t_id = int(masked.argmax())
        prefix.append(t_id)
        cur = torch.cat([cur, torch.tensor([[t_id]])], dim=1)
    label = next(lab for lab, s in seqs.items() if s == prefix)
    rows.append({"query": q["id"], "lang": q["lang"], "text": q["text"], "gold": gold,
                 "free": free, "free_valid": word in LABELS, "free_right": word == gold,
                 "constrained": label, "constrained_right": label == gold,
                 "mass_on_allowed_first_tokens": round(mass, 4),
                 "first_step": {"tokens": [tok.decode([i]) for i in keep], "ids": keep,
                                "scores": [round(float(logits0[i]), 4) for i in keep]}})
    print(q["id"], gold, "|", free[:30].replace("\n", " "), "|", label, round(mass, 3), flush=True)

out = {"model": U.LLM_INSTRUCT, "source": SOURCE,
       "determinism": {"greedy_alone_and_in_a_batch_of_8": greedy_rows, "seeded_sampling": seeded},
       "constrained": {"prompt": ASK, "labels": LABELS, "first_token_of_each_label": {lab: tok.decode([first[lab]]) for lab in LABELS},
                       "first_token_id_of_each_label": first, "rows": rows}}
path = U.DATA / "runs" / "d4_1_decoding.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("wrote", path, len(rows), "queries")
n = len(rows)
print("free: valid", sum(r["free_valid"] for r in rows), "right", sum(r["free_right"] for r in rows), "of", n)
print("constrained: right", sum(r["constrained_right"] for r in rows), "of", n)
print("greedy alone vs batch: same", sum(r["same"] for r in greedy_rows), "of", len(greedy_rows),
      "max score diff", max(r["max_abs_score_difference_first_token"] for r in greedy_rows))
print("seeded:", seeded["seed_7_first_run"] == seeded["seed_7_second_run"], seeded["seed_7_first_run"] != seeded["seed_8"])
