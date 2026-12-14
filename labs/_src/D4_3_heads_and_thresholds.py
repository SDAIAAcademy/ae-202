# %% [markdown]
# # Lab 4.3 · Heads, losses and thresholds
#
# Day 4 · Session 3 (Output heads, losses and thresholds) · 25 min.
#
# The cooperative's director wants the shop to list a woven piece under **every** motif it
# carries. Many pieces join two panels, so one photograph can show stripes and stars. You put
# a new head on the frozen image backbone of Day 2 and find out which head, which loss and which
# threshold answer that question: you count two heads, train a softmax head and a sigmoid head on
# the same features, catch a threshold applied to the wrong numbers, and choose one threshold per
# motif on validation data.
#
# **Tasks**
# - [ ] Count two heads before you train · 4 min
# - [ ] Softmax or one sigmoid per motif · 7 min
# - [ ] Logits or probabilities at threshold time · 5 min
# - [ ] One threshold per motif from validation data · 6 min
# - [ ] Match the head to the task · 3 min
# - [ ] ✱ Stretch · Train the sigmoid head on batches sorted by motif and read the loss log
#
# AI policy for this lab: an assistant may explain and hint, one step at a time.
# The lab uses the ResNet-18 weights of Lab 2.2 (about 45 MB, fetched once) and draws its
# pieces from the textile photographs; nothing else is downloaded.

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

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cooperative as U

M = U.CLASSES
Xtr, Ytr = U.pieces("train", U.pick(1200, 240), seed=1)
Xva, Yva = U.pieces("val", U.pick(400, 160), seed=2)
Xte, Yte = U.pieces("test", U.pick(600, 160), seed=3)
print(f"mode {U.MODE}: {len(Xtr)} pieces to train, {len(Xva)} to validate, {len(Xte)} to test; each {tuple(Xtr.shape[1:])}")
print(f"pieces with two motifs: {int((Ytr.sum(1) == 2).sum())} of {len(Ytr)} in training")
print("first piece carries:", [M[i] for i in Ytr[0].nonzero().flatten().tolist()])

m = U.backbone().eval()
body = nn.Sequential(*list(m.children())[:-2])          # every block, without the average and the 1,000-class layer

# %% [markdown]
# ## 1 · Count two heads before you train
#
# The backbone ends in a map of features. For a piece of 64 by 128 pixels the map is 512
# channels of 2 by 4 positions. A head can **average** each channel over the positions (512
# numbers) or **flatten** the whole map (512 × 2 × 4 numbers), then apply one linear layer to
# the 8 motifs.
#
# ✏️ **Exercise** · Return the number of weights of that linear layer, biases included.

# %%
def head_weights(channels, height, width, classes, flatten):
    # BEGIN SOLUTION
    inputs = channels * height * width if flatten else channels
    return inputs * classes + classes
    # END SOLUTION

# %%
with torch.no_grad():
    fmap = body(U.to_backbone_input(Xtr[:1], size=(64, 128)))
c, h, w = fmap.shape[1:]
print("the last map of one piece:", tuple(fmap.shape[1:]))
try:
    counts = {k: head_weights(c, h, w, 8, k == "flatten") for k in ("average", "flatten")}
except NotImplementedError:
    counts = {"average": c * 8 + 8, "flatten": c * h * w * 8 + 8}
assert counts["average"] == U.n_params(nn.Linear(c, 8)), "average: one input per channel"
assert counts["flatten"] == U.n_params(nn.Linear(c * h * w, 8)), "flatten: channels x height x width inputs"
flat_head = nn.Linear(c * h * w, 8)
with torch.no_grad():
    one_photo = body(U.to_backbone_input(Xtr[:1, :, :, :48], size=64))      # one panel only: 64 x 64
try:
    flat_head(one_photo.flatten(1))
    other = "runs"
except RuntimeError:
    other = "fails: the layer expects a fixed number of inputs"
print(f"average then linear: {counts['average']:,} weights; flatten then linear: {counts['flatten']:,} weights")
print(f"one panel alone gives a map of {tuple(one_photo.shape[1:])}; the flattened head {other}; the averaged head runs")

# %% [markdown]
# **Look at** the ratio: the flattened head has eight times the weights for the same 8 answers,
# and it accepts one picture size only. Averaging asks "is this motif anywhere?", which is the
# question here.

# %%
def features(X, bs=100):
    with torch.no_grad():
        return torch.cat([m.avgpool(body(U.to_backbone_input(X[i:i + bs], size=(64, 128)))).flatten(1)
                          for i in range(0, len(X), bs)])

t = time.time()
Ftr, Fva, Fte = features(Xtr), features(Xva), features(Xte)
mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
Ztr, Zva, Zte = (Ftr - mu) / sd, (Fva - mu) / sd, (Fte - mu) / sd
print(f"512 averaged features for {len(Ftr) + len(Fva) + len(Fte)} pieces in {time.time() - t:.0f} s")

# %% [markdown]
# ## 2 · Softmax or one sigmoid per motif
#
# Two heads of the same shape, `nn.Linear(512, 8)`, trained on the same features. They differ in
# how their 8 scores are read and in the loss.
#
# - **softmax**: the 8 motifs share one unit of probability. Its loss is cross-entropy against
#   the motifs of the piece, each with an equal share (`Y / Y.sum(1)`).
# - **sigmoid**: each motif gets its own probability between 0 and 1. Its loss is binary
#   cross-entropy against the 0/1 table `Y`.
#
# ✏️ **Exercise** · Return the loss for a batch of raw scores `logits` (N × 8) and targets `Y`.
# Both library functions take raw scores and apply the softmax or the sigmoid themselves.

# %%
def loss_for(kind, logits, Y):
    # BEGIN SOLUTION
    if kind == "softmax":
        return F.cross_entropy(logits, Y / Y.sum(1, keepdim=True))
    return F.binary_cross_entropy_with_logits(logits, Y)
    # END SOLUTION

# %%
def _loss_for(kind, logits, Y):
    if kind == "softmax":
        return F.cross_entropy(logits, Y / Y.sum(1, keepdim=True))
    return F.binary_cross_entropy_with_logits(logits, Y)

try:
    loss_for("sigmoid", torch.zeros(2, 8), Ytr[:2])
except NotImplementedError:
    loss_for = _loss_for
for kind in ("softmax", "sigmoid"):
    z = torch.randn(4, 8)
    assert torch.allclose(loss_for(kind, z, Ytr[:4]), _loss_for(kind, z, Ytr[:4])), f"{kind}: check the loss and its input"


def train_head(kind, X=Ztr, Y=Ytr, epochs=40, order=None):
    """The five lines of Day 1 on fixed features. order: None shuffles every epoch; an index
    tensor keeps that order (the stretch)."""
    torch.manual_seed(0)
    head = nn.Linear(512, 8)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3, weight_decay=1e-3)
    g = torch.Generator().manual_seed(0)
    log = []
    for epoch in range(epochs):
        perm = order if order is not None else torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            loss = loss_for(kind, head(X[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            log.append(loss.item())
    return head, log


def probs(kind, logits):
    return torch.softmax(logits, 1) if kind == "softmax" else torch.sigmoid(logits)


def scores(D, Y):
    """D and Y: N x 8 of 0/1. Precision and recall over every motif decision, the share of pieces
    with exactly the right motifs, and the share of two-motif pieces with both motifs found."""
    tp = float((D * Y).sum())
    two = Y.sum(1) == 2
    return {"precision": tp / max(1.0, float(D.sum())), "recall": tp / float(Y.sum()),
            "exact": float((D == Y).all(1).float().mean()),
            "both_found": float(((D * Y).sum(1)[two] == 2).float().mean())}


heads, results = {}, {}
for kind in ("softmax", "sigmoid"):
    heads[kind], log = train_head(kind)
    with torch.no_grad():
        P = probs(kind, heads[kind](Zte))
        train_loss = float(loss_for(kind, heads[kind](Ztr), Ytr))
    results[kind] = {**scores((P > 0.5).float(), Yte), "train_loss": train_loss,
                     "most_motifs_over_half": int((P > 0.5).sum(1).max())}
print(f"{'head':8s} {'train loss':>10s} {'precision':>10s} {'recall':>7s} {'exact set':>10s} {'both of two':>12s} {'most over 0.5':>14s}")
for kind, r in results.items():
    print(f"{kind:8s} {r['train_loss']:10.3f} {r['precision']:10.3f} {r['recall']:7.3f} {r['exact']:10.3f} {r['both_found']:12.3f} {r['most_motifs_over_half']:14d}")
two_share = float((Ytr.sum(1) == 2).float().mean())
print(f"the softmax loss cannot fall below ln 2 = 0.693 on a two-motif piece; {two_share:.0%} of the pieces have two:"
      f" a floor of {two_share * math.log(2):.3f} for the mean")
assert results["softmax"]["most_motifs_over_half"] <= 1
assert results["sigmoid"]["both_found"] > results["softmax"]["both_found"]

# %% [markdown]
# **Look at** the last two columns. Softmax probabilities add up to 1, so two motifs can never
# both pass 0.5: the softmax head never finds both motifs of a piece, however well it is
# trained, and its loss stops above its floor. The sigmoid head answers eight separate yes/no
# questions.

# %% [markdown]
# ## 3 · Logits or probabilities at threshold time
#
# A colleague wrote the shop's tagging function. It compares the raw scores of the sigmoid head
# with 0.5:
#
# ```python
# def tag_v1(logits):
#     return logits > 0.5
# ```
#
# ✏️ **Exercise** · Write `tag(logits, t)`, which returns the motif decisions at a **probability**
# threshold `t`. Then the cell counts how many decisions `tag_v1` gets wrong.

# %%
def tag(logits, t=0.5):
    # BEGIN SOLUTION
    return torch.sigmoid(logits) > t
    # END SOLUTION

# %%
def tag_v1(logits):
    return logits > 0.5

with torch.no_grad():
    L = heads["sigmoid"](Zte)
try:
    D = tag(L, 0.5)
except NotImplementedError:
    tag = lambda logits, t=0.5: torch.sigmoid(logits) > t
    D = tag(L, 0.5)
assert torch.equal(D, torch.sigmoid(L) > 0.5), "apply the sigmoid before the probability threshold"
assert torch.equal(tag(L, 0.3), L > math.log(0.3 / 0.7)), "a probability threshold t is the logit threshold log(t / (1 - t))"
D1 = tag_v1(L)
changed = int((D != D1).sum())
s_right, s_v1 = scores(D.float(), Yte), scores(D1.float(), Yte)
print(f"decisions that differ: {changed} of {D.numel()} ({len(L)} pieces x 8 motifs)")
print(f"probability > 0.5 : precision {s_right['precision']:.3f}, recall {s_right['recall']:.3f}")
print(f"logit > 0.5       : precision {s_v1['precision']:.3f}, recall {s_v1['recall']:.3f}"
      f"  (the same as probability > {1 / (1 + math.exp(-0.5)):.3f})")
assert changed > 0

# %% [markdown]
# **Look at** the second threshold. A logit of 0.5 is a probability of 0.62, so `tag_v1` is a
# stricter rule than anyone chose: fewer tags, lower recall, and no error message. A threshold is
# a number on one scale. Write down which scale, next to the number.

# %% [markdown]
# ## 4 · One threshold per motif from validation data
#
# The director's rule: the shop may list a few pieces under a wrong motif, but it must list at
# least 90% of the pieces that carry each motif. So the threshold of each motif is the
# **highest** one whose recall on the validation pieces is still at least 0.90.
#
# ✏️ **Exercise** · Given the validation probabilities `p` and the 0/1 labels `y` of one motif,
# return the highest threshold of `grid` with a recall of at least `floor`.

# %%
grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]


def threshold_for_recall(p, y, floor=0.9):
    # BEGIN SOLUTION
    best = grid[0]
    for t in grid:
        if float(((p > t) & (y == 1)).sum()) / float((y == 1).sum()) >= floor:
            best = t
    return best
    # END SOLUTION

# %%
def _threshold_for_recall(p, y, floor=0.9):
    ok = [t for t in grid if float(((p > t) & (y == 1)).sum()) / float((y == 1).sum()) >= floor]
    return max(ok) if ok else grid[0]

with torch.no_grad():
    Pva, Pte = torch.sigmoid(heads["sigmoid"](Zva)), torch.sigmoid(heads["sigmoid"](Zte))
try:
    thresholds = [threshold_for_recall(Pva[:, j], Yva[:, j]) for j in range(8)]
except NotImplementedError:
    threshold_for_recall = _threshold_for_recall
    thresholds = [threshold_for_recall(Pva[:, j], Yva[:, j]) for j in range(8)]
assert thresholds == [_threshold_for_recall(Pva[:, j], Yva[:, j]) for j in range(8)], "the highest threshold that keeps recall >= floor"
per_motif = []
print(f"{'motif':9s} {'threshold':>9s} {'test recall':>12s} {'test precision':>15s}   at 0.5: recall precision")
for j, name in enumerate(M):
    d = Pte[:, j] > thresholds[j]
    d5 = Pte[:, j] > 0.5
    y = Yte[:, j] == 1
    rec, pre = float((d & y).sum() / y.sum()), float((d & y).sum() / max(1, int(d.sum())))
    rec5, pre5 = float((d5 & y).sum() / y.sum()), float((d5 & y).sum() / max(1, int(d5.sum())))
    per_motif.append({"motif": name, "threshold": thresholds[j], "recall": round(rec, 3), "precision": round(pre, 3),
                      "recall_at_0.5": round(rec5, 3), "precision_at_0.5": round(pre5, 3)})
    print(f"{name:9s} {thresholds[j]:9.2f} {rec:12.3f} {pre:15.3f}   {rec5:16.3f} {pre5:9.3f}")
Dt = torch.stack([Pte[:, j] > thresholds[j] for j in range(8)], 1).float()
s_thr = scores(Dt, Yte)
print(f"all motifs, own thresholds: precision {s_thr['precision']:.3f}, recall {s_thr['recall']:.3f}")

# %% [markdown]
# **Look at** the spread of the thresholds and at the test recall. Each motif got its own
# threshold, chosen on validation pieces and checked once on test pieces. A motif the head
# knows well keeps a high threshold; a motif it confuses needs a low one, and pays in precision.
# Some test recalls fall below 0.90: with about 80 validation pieces per motif, a threshold is
# itself an estimate. Report the recall on the test pieces, not the floor you aimed for.

# %% [markdown]
# ## 5 · Match the head to the task
#
# ✏️ **Exercise** · For each task, give the output (`"softmax"`, `"sigmoid"` or `"none"`, the raw
# number) and the loss (`"cross-entropy"`, `"binary cross-entropy"` or `"mean squared error"`).

# %%
tasks = ["the one pattern of a single photograph", "every motif on a two-panel piece",
         "the width of a rug in centimetres", "the next token of a product line"]


def heads_for_tasks():
    # BEGIN SOLUTION
    return {tasks[0]: ("softmax", "cross-entropy"), tasks[1]: ("sigmoid", "binary cross-entropy"),
            tasks[2]: ("none", "mean squared error"), tasks[3]: ("softmax", "cross-entropy")}
    # END SOLUTION

# %%
_key = {tasks[0]: ("softmax", "cross-entropy"), tasks[1]: ("sigmoid", "binary cross-entropy"),
        tasks[2]: ("none", "mean squared error"), tasks[3]: ("softmax", "cross-entropy")}
try:
    mine = heads_for_tasks()
except NotImplementedError:
    mine = _key
for t_ in tasks:
    print(f"{t_:40s} {str(mine.get(t_)):42s} {'right' if mine.get(t_) == _key[t_] else 'check again'}")

U.save_reference("d4_3_heads", {
    "map": [int(c), int(h), int(w)], "head_weights": counts,
    "pieces": {"train": len(Xtr), "val": len(Xva), "test": len(Xte), "two_motif_share_train": round(two_share, 3)},
    "heads": {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in r.items()} for k, r in results.items()},
    "threshold_scale": {"changed": changed, "decisions": D.numel(), "right": {k: round(v, 3) for k, v in s_right.items()},
                        "logit_cut": {k: round(v, 3) for k, v in s_v1.items()}},
    "per_motif": per_motif, "own_thresholds": {k: round(v, 3) for k, v in s_thr.items()}})

# %% [markdown]
# ## ✱ Stretch · Batches sorted by motif
#
# Sort the training pieces by their first motif (`order = torch.argsort(Ytr.argmax(1), stable=True)`)
# and train the sigmoid head with `train_head("sigmoid", order=order, epochs=3)`. Plot the batch
# losses of the log. What does the head learn within one run of a motif, and what happens at
# the next? (Day 1 showed the same fault on a single-label network.)

# %% [markdown]
# ## Check yourself
#
# 1. A rug carries three motifs. What is the largest probability a softmax head can give to all
#    three at once?
# 2. A model's scores are logits. A report says "threshold 0.0". Which probability is that?
# 3. Why is each motif's threshold chosen on validation pieces and not on test pieces?
#
# <details><summary>Answers</summary>
#
# 1. One third each: the probabilities share one unit. None of them passes 0.5.
# 2. 0.5: the sigmoid of 0 is one half. A logit threshold t is a probability threshold
#    1 / (1 + e^(-t)).
# 3. A threshold is a setting fitted to data. Fitted on the test pieces, the test score would
#    flatter the head; the test set is opened once, at the end.
# </details>
#
# ## Carry forward
#
# The capstone's image option is single-label: one pattern per photograph, a softmax head.
# If you tag several labels, report the threshold of each label and the scale it is on.
