# Changes

## 2027.3.0 (2026-12-14)

Alignment of the AI Engineering path: AE-301 is dissolved, and its Arabic text handling moves here; output heads, losses and thresholds get a session of their own.

- Replaced: day 4, session 3, "Limits: fabrication, cut-off and context" (owned by FN-105) by "Output heads, losses and thresholds": `every-network-ends-in-a-head`, `logits-or-probabilities`, `threshold-per-label`, `read-the-loss-log` and the checkpoint `check-heads` are new; `head-average-or-flatten`, `several-labels` and `sigmoid-per-label` moved here from day 2 with their ids, the first now counted for ResNet-18 as well. Lab 4.3 "Probe the limits" is replaced by Lab 4.3 "Heads, losses and thresholds" (`D4_3_heads_and_thresholds.ipynb`): a softmax and a sigmoid head on the same frozen features of two-panel pieces, a threshold applied to logits, and one threshold per motif for a recall floor. `labs/cooperative.py` gains `pieces()`. The old lab, its logged runs, its reference and its helpers in `llm_tasks.py` and `_tools/make_runs.py` are removed.
- Re-aimed: day 4, session 1, "Next-token prediction and sampling" becomes "Sampling mechanics": top-k beside top-p, determinism (greedy decoding, seeds, batches; `greedy-decoding` rewritten) and a constrained-decoding mask (`constrained-decoding`, new), with measured numbers from the new `labs/_tools/make_decoding.py` (`labs/data/runs/d4_1_decoding.json`). `one-token-at-a-time` is now a recall of FN-105; `three-drafts` and `what-checks-miss` moved into the notes of `eight-settings`. Lab 4.1 keeps its file name and gets a seed task and a mask task; the live run is now the stretch.
- Added: `normalise-arabic` (day 3, session 1) and a Gulf-dialect row in `how-customers-write`; `three-bills` prices the Arabic difference. Lab 3.1, task 4 has participants write the normaliser (Arabic-Indic digits included); task 5 adds the price.
- Merged: `diffusion-models` and `vision-language-models` into one slide (`diffusion-models`); `open-weight-or-hosted` into `screen-then-compare`; `order-needs-position` (day 3) and `other-usual-suspects` (day 1) into notes.
- Outcomes: LO6 now names the seed and the constrained-decoding mask; LO8 is new (output head, loss and threshold).
- Pointers: AE-301 and AE-309 replaced by AE-310 (model adaptation) and AE-408 (multimodal and speech).
- Pace: on-slide words per day cut to the band (day 1 2,913 to 2,577; day 2 2,705 to 2,431; day 3 2,916 to 2,596; day 4 3,895 to 2,597).
- Bank: 20 longer practice items added (scenarios, logs and cases) (`q-shapes-01` to `q-choice-06`, two of them choose-two); `q-window-01`, `q-limits-01` and `q-limits-02` removed with the session they tested; `q-head-01` and `q-labels-01` now point at day 4, session 3 and LO8.
- Sources: PyTorch reproducibility notes; Fan, Lewis and Dauphin (2018) for top-k; Willard and Louf (2023) for constrained decoding.
- Review fixes: the probabilities of `scores-to-probabilities`, `temperature` and `nucleus-sampling` and the table of Lab 4.1, task 1 are labelled as shared among the 200 saved scores, with the full-vocabulary caveat in the notes; `threshold-per-label` recalls AE-201's thresholds; the gloss of مدرسه in `normalise-arabic` and Lab 3.1 is "his teacher"; the catalogue totals of `three-bills` are rounded as the estimates they are; the stale "limits" pointers of day 1, day 3 and the day 4 title notes now name the heads session; `labs/data/reference/d2_3_results_full.json` records the small network's 25,096 weights.
- Case study: the cooperative and its three models are described instead of named (the cooperative of weavers and basket makers; the pattern classifier, the catalogue search and the description drafter). The helpers module is renamed `labs/cooperative.py` (`import cooperative as U`); the capstone starter takes `classifier`, `search` or `drafter`; the use-case keys and option ids of `data/shortlist.json`, `data/measurements.json` and `data/reference/d4_4_table.json` follow (`classifier-frozen`, `search-embeddings-paired`, `drafter-small-strict` and so on).

## 2027.2.0 (2026-11-24)

- Added: `batches-by-class` and `batches-by-class-fix` (day 1, session 4): reading the batch log of training data stored class by class, and shuffling the examples rather than the batches.
- Added: `head-average-or-flatten` (day 2, session 1): the weights of the layer after an average over positions and after flattening.
- Added: `several-labels` and `sigmoid-per-label` (day 2, session 2): independent sigmoids with binary cross-entropy for several labels per example, against a softmax head.
- Added: a stretch exercise in Lab 2.1 that counts the last layer of the network with the map flattened instead of averaged, with its solution and check.
- Added: the PyTorch page on `BCEWithLogitsLoss` to the sources.
- Added: three practice questions, `q-order-01`, `q-head-01` and `q-labels-01`.
- Added: `labs/_tools/make_heads_and_order.py`, which computes the numbers of the new slides into `labs/data/reference/heads_and_order.json`.
- Tightened: the warning on `mini-batches` (day 1) now covers only inputs shuffled without their labels; a bullet of `eight-hundred-labels` and the callout of `cnn-result` (day 2) moved into the notes.
