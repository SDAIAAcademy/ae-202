# %% [markdown]
# # Lab 4.1 · Sampling mechanics
#
# Day 4 · Session 1 (Sampling mechanics) · 25 min.
#
# The online shop manager wants the description drafter to write one line for each of the shop's 2,000 products, and
# the search team wants the small model to name the pattern a customer asks for. Before anyone
# picks a setting, you take the draw apart: temperature, top-p and top-k on one real next-token
# distribution of the small model; what a seed and a batch do to repeatability; a mask that
# allows only valid answers; and, over 800 logged drafts, what the settings do to the rules.
#
# **Tasks**
# - [ ] Temperature on a real distribution · 5 min
# - [ ] Top-p and top-k by hand · 4 min
# - [ ] Seeds, greedy decoding and batches · 5 min
# - [ ] A constrained-decoding mask · 6 min
# - [ ] Variation, length and rule violations · 5 min
# - [ ] ✱ Stretch · Run the model yourself: five drafts at a temperature and seed of your choice, then the same five again
#
# AI policy for this lab: an assistant may explain and hint, one step at a time. The model
# under test is the object you measure, not a source of answers.
# The lab reads supplied logged runs of the model (`data/runs/d4_1.jsonl` and
# `data/runs/d4_1_decoding.json`); with a live model (Colab, or a local run) the stretch adds a
# run of your own.

# %%
# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/ae-202.git"
    if not Path("/content/ae-202").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/ae-202"], check=True)
    os.chdir("/content/ae-202/labs")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-colab.txt"], check=True)
else:
    while not Path("_tools").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import json
import re
from collections import Counter
import numpy as np
import cooperative as U
import llm_tasks as T

rows = U.runs("d4_1")
dec = json.loads((U.DATA / "runs" / "d4_1_decoding.json").read_text(encoding="utf-8"))
nxt = json.loads((U.DATA / "runs" / "d4_1_next_token.json").read_text(encoding="utf-8"))
logits = np.array(nxt["logits"])
tokens = nxt["tokens"]
print(f"{len(rows)} logged drafts of {rows[0]['model']}; {rows[0]['source']}")
print(f"next-token scores: the {len(tokens)} highest of {nxt['vocabulary_size']:,} tokens "
      f"(they hold {nxt['mass_of_these_at_temperature_1']:.4f} of the probability at temperature 1)")
print("the prompt:", nxt["prompt"].replace("\n", " | "))

# %% [markdown]
# ## 1 · Temperature on a real distribution
#
# The model does not write a sentence. It gives every token of its vocabulary a score (a
# logit) for the next position; a token is drawn; the model is run again. `logits` holds
# the scores for the first token of the product line above.
#
# ✏️ **Exercise** · Turn scores into probabilities at temperature `t`: divide the scores by `t`,
# then apply the softmax. Subtract the largest score first so that the exponential stays small.

# %%
def probabilities(logits, t):
    # BEGIN SOLUTION
    z = (logits - logits.max()) / t
    e = np.exp(z)
    return e / e.sum()
    # END SOLUTION

# %%
# Check, with a safety net: the cells below still run when the exercise is not done yet
def _probabilities(logits, t):
    e = np.exp((logits - logits.max()) / t)
    return e / e.sum()

try:
    probabilities(logits, 1.0)
except NotImplementedError:
    probabilities = _probabilities
assert np.allclose(probabilities(logits, 0.7), _probabilities(logits, 0.7)), "divide by t, then softmax"
assert abs(probabilities(logits, 1.5).sum() - 1) < 1e-9


def needed_for(p, share=0.9):
    """How many of the most likely tokens are needed to hold `share` of the probability."""
    return int(np.searchsorted(np.cumsum(np.sort(p)[::-1]), share) + 1)


print(f"{'temperature':>11s}  {'first':>7s} {'second':>7s} {'third':>7s}   of the 200: tokens for 90%")
for t in (0.2, 0.7, 1.0, 1.5):
    p = probabilities(logits, t)
    print(f"{t:11.1f}  {p[0]:7.3f} {p[1]:7.3f} {p[2]:7.3f}   {needed_for(p):4d}")
print("the three most likely tokens:", [tokens[i] for i in range(3)])

# %% [markdown]
# **Look at** the last column. The order of the tokens never changes: temperature changes
# how much of the probability the first ones hold. Close to 0 the first token takes
# everything, which is why "temperature 0" means "always take the most likely token". Above
# 1 the tail gains: tokens the model scored as unlikely are drawn. Every number here is over the
# 200 saved scores, shared again to sum to 1; on the full vocabulary the tail at 1.5 is wider still.

# %% [markdown]
# ## 2 · Top-p and top-k by hand
#
# Two ways to cut the tail before the draw. **Top-k** keeps the k most likely tokens. **Top-p**
# (nucleus sampling) keeps the most likely tokens until their probabilities add up to `top_p`.
# Both then share the probability again among the tokens kept.
#
# ✏️ **Exercise** · `p` is sorted from the most to the least likely token. Return an array of
# the same length: the kept tokens renormalised to sum to 1, zeros for the dropped ones. The
# token that crosses `top_p` is kept.

# %%
def nucleus(p, top_p):
    # BEGIN SOLUTION
    keep = np.cumsum(p) - p < top_p
    q = np.where(keep, p, 0.0)
    return q / q.sum()
    # END SOLUTION

# %%
def _nucleus(p, top_p):
    q = np.where(np.cumsum(p) - p < top_p, p, 0.0)
    return q / q.sum()


def top_k(p, k):
    """The k most likely tokens of a sorted p, renormalised."""
    q = np.where(np.arange(len(p)) < k, p, 0.0)
    return q / q.sum()


try:
    nucleus(probabilities(logits, 1.0), 0.9)
except NotImplementedError:
    nucleus = _nucleus
assert np.allclose(nucleus(np.array([0.5, 0.3, 0.15, 0.05]), 0.7), [0.625, 0.375, 0, 0]), "keep the token that crosses top_p"
print(f"{'temperature':>11s} {'top_p 0.9 keeps':>16s} {'top_k 40 keeps':>15s}   (tokens that can still be drawn)")
for t in (0.7, 1.0, 1.5):
    p = probabilities(logits, t)
    print(f"{t:11.1f} {int((nucleus(p, 0.9) > 0).sum()):16d} {int((top_k(p, 40) > 0).sum()):15d}")
p15 = probabilities(logits, 1.5)
for top_p in (1.0, 0.9, 0.5):
    q = nucleus(p15, top_p)
    kept = int((q > 0).sum())
    print(f"temperature 1.5, top_p {top_p:3.1f}: {kept:3d} tokens; the first has {q[0]:.3f}; the last kept: {tokens[kept - 1]!r}")

# %% [markdown]
# **Look at** the two middle columns. Top-k keeps the same number of tokens whatever the
# distribution looks like; top-p adapts: few tokens where the model is sure, many where it is
# not. Temperature 1.5 opened the tail and the nucleus closes it again: the two settings pull
# in opposite directions, and a request always carries both. Hosted interfaces apply them in a
# fixed order (usually temperature first); read the documentation of the one you call.

# %% [markdown]
# ## 3 · Seeds, greedy decoding and batches
#
# A draw is made by a random number generator. Its **seed** fixes the sequence of random numbers.
#
# ✏️ **Exercise** · Draw one token index from the distribution `p` with a generator seeded by
# `seed`: `np.random.default_rng(seed).choice(len(p), p=p)`.

# %%
def draw(p, seed):
    # BEGIN SOLUTION
    return int(np.random.default_rng(seed).choice(len(p), p=p))
    # END SOLUTION

# %%
try:
    draw(p15, 0)
except NotImplementedError:
    draw = lambda p, seed: int(np.random.default_rng(seed).choice(len(p), p=p))
p07 = nucleus(probabilities(logits, 0.7), 1.0)
assert draw(p07, 7) == draw(p07, 7), "the same seed must give the same draw"
print("seed 7, five times:", [tokens[draw(p07, 7)] for _ in range(5)])
print("seeds 0 to 9      :", [tokens[draw(p07, s)] for s in range(10)])

det = dec["determinism"]
g = det["greedy_alone_and_in_a_batch_of_8"]
print(f"\ngreedy decoding, {len(g)} products, each alone and inside one padded batch of {len(g)}:")
for r in g:
    print(f"  {r['case']}: same text {str(r['same']):5s}  largest change of a first-token score {r['max_abs_score_difference_first_token']:.1e}")
sd = det["seeded_sampling"]
print(f"\nsampling at temperature {sd['temperature']}: seed 7 twice gives the same text: {sd['seed_7_first_run'] == sd['seed_7_second_run']};"
      f" seed 8 gives another: {sd['seed_7_first_run'] != sd['seed_8']}")
U.save_reference("d4_1_determinism", {"same_text": sum(r["same"] for r in g), "products": len(g),
                                      "largest_score_change": max(r["max_abs_score_difference_first_token"] for r in g)})

# %% [markdown]
# **Look at** the score changes. Every text stayed the same here, yet no score was identical: the
# batch moved them in the fifth decimal. Greedy decoding has no draw, and a seed repeats a draw on
# the same machine and software. Neither promises the same numbers elsewhere: padding a prompt into
# a batch changes the order in which the same sums are added, and floating-point sums depend on the
# order. A change that small flips a token only when the two best scores are that close, which
# happens rarely, but over 2,000 products and 40 tokens each it happens somewhere. That is why a
# hosted model at temperature 0 can still answer differently: write "repeatable within this setup",
# never "deterministic".

# %% [markdown]
# ## 4 · A constrained-decoding mask
#
# The search team asks the model which pattern a customer wants, and needs one of eight words
# back. A **constrained decoder** sets the score of every token that cannot continue a valid
# answer to minus infinity before each draw. The eight pattern names start with eight different
# tokens, so here one mask on the first token decides the answer.
#
# ✏️ **Exercise** · Return a copy of `scores` in which every position not in `allowed` is `-np.inf`.

# %%
def mask(scores, allowed):
    # BEGIN SOLUTION
    out = np.full_like(scores, -np.inf)
    out[allowed] = scores[allowed]
    return out
    # END SOLUTION

# %%
C = dec["constrained"]
first_ids = C["first_token_id_of_each_label"]
label_of = {i: lab for lab, i in first_ids.items()}
try:
    mask(np.zeros(3), [1])
except NotImplementedError:
    def mask(scores, allowed):
        out = np.full_like(scores, -np.inf)
        out[allowed] = scores[allowed]
        return out
assert np.isneginf(mask(np.array([1.0, 2.0, 3.0]), [0, 2])[1]), "every position outside allowed is -inf"
crow = C["rows"]
mine = []
for r in crow:
    fs = r["first_step"]
    ids, sc = fs["ids"], np.array(fs["scores"])
    allowed = [k for k, i in enumerate(ids) if i in label_of]
    mine.append(label_of[ids[int(np.argmax(mask(sc, allowed)))]])
assert mine == [r["constrained"] for r in crow], "your mask should give the logged constrained answers"
n = len(crow)
free_valid = sum(r["free_valid"] for r in crow)
free_right = sum(r["free_right"] for r in crow)
con_right = sum(r["constrained_right"] for r in crow)
labels = set(first_ids)
found = [next((w for w in re.findall(r"[a-z]+", r["free"].lower()) if w in labels), None) for r in crow]
found_valid = sum(f is not None for f in found)
found_right = sum(f == r["gold"] for f, r in zip(found, crow))
print("the question:", C["prompt"].split("\n")[1])
print(f"\n{str(n) + ' queries':38s}{'valid answer':>13s} {'right answer':>13s}")
print(f"{'free reply':38s}{free_valid:13d} {free_right:13d}")
print(f"{'free reply, first pattern word in it':38s}{found_valid:13d} {found_right:13d}")
print(f"{'masked':38s}{n:13d} {con_right:13d}")
print("\nthe masked answers:", dict(Counter(mine).most_common()))
mass_r = [r["mass_on_allowed_first_tokens"] for r in crow if r["constrained_right"]]
mass_w = [r["mass_on_allowed_first_tokens"] for r in crow if not r["constrained_right"]]
print(f"\nprobability the free model gave to the eight allowed first tokens: median {np.median(mass_r):.2f} when the masked answer was right,"
      f" {np.median(mass_w) if mass_w else float('nan'):.2f} when it was wrong")
print("\nwhere the free reply named the right pattern and the mask did not:")
for r in [r for r, f in zip(crow, found) if f == r["gold"] and not r["constrained_right"]][:3]:
    print(f"  {r['query']}  free: {r['free'][:40]!r:44s} masked: {r['constrained']:9s} wanted: {r['gold']}")
U.save_reference("d4_1_constrained", {"queries": n, "free_valid": free_valid, "free_right": free_right,
                                      "found_valid": found_valid, "found_right": found_right,
                                      "masked_valid": n, "masked_right": con_right, "masked_answers": dict(Counter(mine)),
                                      "median_mass_right": round(float(np.median(mass_r)), 3),
                                      "median_mass_wrong": round(float(np.median(mass_w)), 3) if mass_w else None})

# %% [markdown]
# **Look at** the masked answers and the three rows printed last. The mask makes every answer
# valid, so a program can always parse it; it cannot make an answer right. Most masked answers are
# one word, the word this small model prefers to start with whatever the query says, and in a few
# queries the free reply reached the right pattern a few words into a sentence, after the mask had
# already decided on the first token. The probability on the eight allowed words is a little higher
# when the answer is right, but the two medians are too close to flag the wrong ones. What helps:
# solved examples in the prompt (Lab 4.2), room for a short reason before the masked field, or a
# model that follows the instruction. JSON schemas and grammars in serving libraries mask the same
# way, token by token.

# %% [markdown]
# ## 5 · Variation, length and rule violations
#
# Each of the 20 products was drafted five times at each of eight settings. Two numbers for
# variation are given: how many of the five drafts are different texts, and the share of words
# two drafts have in common.

# %%
distinct = lambda texts: len(set(texts))
settings = list(T.SETTINGS)
cases = list(dict.fromkeys(r["case"] for r in rows))


def drafts(setting, case):
    return [r["text"] for r in rows if r["setting"] == setting and r["case"] == case]


def shared_words(texts):
    """How alike the drafts of one product are: the mean share of words that two drafts have in common."""
    sets = [set(t.lower().split()) for t in texts]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean([len(a & b) / max(1, len(a | b)) for a, b in pairs]))


variation = {s: float(np.mean([distinct(drafts(s, c)) for c in cases])) for s in settings}
alike = {s: float(np.mean([shared_words(drafts(s, c)) for c in cases])) for s in settings}
for s in settings[:4]:
    print(f"{s:14s} distinct drafts of five: {variation[s]:.2f}   words shared by two drafts: {alike[s]:.2f}   (means over {len(cases)} products)")
print()
for s in ("T=0", "T=0.7", "T=1.5"):
    print(s)
    for text in drafts(s, cases[0])[:3]:
        print("   ", text.replace("\n", " / ")[:150])

# %% [markdown]
# At temperature 0 the five drafts are one draft. Above 0 the count is 5 of 5 everywhere: a
# measure at its ceiling tells you nothing, so the finer one (shared words) is needed. Read the
# three drafts at 1.5: a wide tail is not "creative", it is noise.
#
# The task has four rules: one sentence, at most 20 words, English only, no price.
# `T.violations(text)` checks them by code and returns `{rule: True when broken}`.
#
# ✏️ **Exercise** · For one setting, return a dictionary with `words` (the mean number of words
# in a draft), one entry per rule (the share of drafts that break it), and `any_violation`
# (the share of drafts that break at least one rule).

# %%
def measure(setting):
    texts = [r["text"] for r in rows if r["setting"] == setting]
    # BEGIN SOLUTION
    checks = [T.violations(t) for t in texts]
    out = {"words": float(np.mean([len(t.split()) for t in texts]))}
    for rule in checks[0]:
        out[rule] = float(np.mean([c[rule] for c in checks]))
    out["any_violation"] = float(np.mean([any(c.values()) for c in checks]))
    return out
    # END SOLUTION

# %%
def _measure(setting):
    texts = [r["text"] for r in rows if r["setting"] == setting]
    checks = [T.violations(t) for t in texts]
    out = {"words": float(np.mean([len(t.split()) for t in texts]))}
    for rule in checks[0]:
        out[rule] = float(np.mean([c[rule] for c in checks]))
    out["any_violation"] = float(np.mean([any(c.values()) for c in checks]))
    return out

try:
    measure(settings[0])
except NotImplementedError:
    measure = _measure
table = {s: {**measure(s), "distinct_of_5": variation[s], "shared_words": alike[s]} for s in settings}
assert all(abs(table[s]["any_violation"] - _measure(s)["any_violation"]) < 1e-9 for s in settings), "any_violation: at least one rule broken"
rules = [k for k in table[settings[0]] if k not in ("words", "any_violation", "distinct_of_5", "shared_words")]
short = {"more than one sentence": ">1 sentence", "more than 20 words": ">20 words", "not English only": "not English", "mentions a price": "price"}
print(f"{'setting':14s} {'shared words':>12s} {'words':>6s} " + " ".join(f"{short[r]:>12s}" for r in rules) + f" {'any rule':>9s}")
for s in settings:
    m = table[s]
    print(f"{s:14s} {m['shared_words']:12.2f} {m['words']:6.1f} " + " ".join(f"{m[r]:12.2f}" for r in rules) + f" {m['any_violation']:9.2f}")
U.save_run("d4_1_table", {"table": table})
U.save_reference("d4_1_table", {"table": table})

# %% [markdown]
# **Look at** four rows, and write down which one surprised you.
#
# - `T=0` breaks a rule in a quarter of its drafts: every one of them is too long. A fixed
#   output is repeatable; it is not thereby right.
# - `T=1.5 p=0.9` is hardly better than `T=1.5`. In task 2 you saw why: at this temperature
#   the nucleus of 0.9 still holds more than a hundred tokens. Only `p=0.5` cuts deep enough.
# - `T=0.7 strict`: the strict instruction takes the violations from 0.44 to 0.05 and halves
#   the length. The instruction did more than any sampling setting.
# - `T=1.5 strict` is as bad as `T=1.5`. An instruction cannot repair a distribution that
#   the temperature has flattened: the rules are in the prompt, the noise is in the draw.
#
# And one thing the table does not show. Read the second draft at 0.7 above: "35 inches".
# The product is 35 cm wide. The four checks are rules that a program can test; whether a
# draft is true to the product is not among them.

# %%
# The drafts behind one cell of the table: change the setting and the rule, and read
worst = [r for r in rows if r["setting"] == "T=1.5" and T.violations(r["text"])["not English only"]]
print(len(worst), "drafts at T=1.5 are not English only; three of them:")
for r in worst[:3]:
    print("   ", r["text"].replace("\n", " / ")[:170])

# %% [markdown]
# ## ✱ Stretch · Run the model yourself
#
# With a live model, draft one product five times at a temperature and seed of your choice, then
# run the same call again. Are the two sets the same? Without a live model, the cell says so.

# %%
MY_TEMPERATURE, MY_TOP_P, MY_SEED = 1.0, 0.9, 7
product = T.products()[3]
runs = [U.try_live(lambda: U.generate(T.description_messages(product), temperature=MY_TEMPERATURE, top_p=MY_TOP_P,
                                      max_new_tokens=48, n=U.pick(5, 2), seed=MY_SEED), "your own five drafts")
        for _ in range(2)]
if all(runs):
    texts = [m["text"] for m in runs[0]]
    for text in texts:
        print("-", text.replace("\n", " / ")[:150])
    print(f"distinct: {distinct(texts)} of {len(texts)}; drafts breaking a rule: {sum(any(T.violations(t).values()) for t in texts)}")
    print("the second call gave the same drafts:", texts == [m["text"] for m in runs[1]])

# %% [markdown]
# ## Check yourself
#
# 1. A colleague sets temperature 0 "so that the model is always right and always the same".
#    What does temperature 0 give, and what does it not give?
# 2. At temperature 1.5 and top_p 0.5, is the output closer to temperature 1.5 or to
#    temperature 0.7? Use your table.
# 3. A masked answer is always one of the eight words. Name one thing the mask cannot tell you.
#
# <details><summary>Answers</summary>
#
# 1. The most likely token at every step: repeatable on one machine and software. It does not
#    make the text right (the drafts at temperature 0 break rules too), and on another machine
#    or inside a batch the scores can shift in the last decimals.
# 2. Closer to 0.7: the nucleus removes most of the tail that temperature 1.5 opened, and
#    the violations fall from 0.93 to 0.56, near the 0.44 of temperature 0.7.
# 3. Whether the word is right. Valid is a property of the format; right needs a label. The
#    probability the model put on the allowed words is a weak hint at best: in these runs its
#    medians for right and wrong answers were close.
# </details>
#
# ## Carry forward
#
# Your table is in `runs/d4_1_table.json`. Lab 4.4 reads the share of clean drafts from it
# when the description drafter is compared with a template and with larger models.
