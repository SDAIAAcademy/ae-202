# Changes

## 2027.8.1 (2026-12-27)

No outcome, slide id, lab, data or question changed.

- Capstone: the last slides name the badge in full, then its Assistant level.

## 2027.8.0 (2026-12-22)

Outcome 1 names work that the labs ask for. No slide, data, lab, lab result or answer key changed.

- Outcome 1 said "given an annotated architecture diagram with five blanks and two generated outputs", and no task hands out that diagram. It now says "given the token counts, attention weights and next-token probabilities they compute in Labs 3.1, 3.2 and 4.1". Its evidence stays.
- README: the outcomes table follows course.json again. LO6 names the seed and the constrained-decoding mask, and LO8 (output heads, losses and thresholds) is in the table.

## 2027.7.0 (2026-12-20)

The course promises only what it holds. No data, lab exercise, lab result or answer key changed.

- Assessment: the supervised entry quiz and exit check are no longer promised, because the course holds no paper for them. Their 20% is shared among the other parts: the capstone repository is now 75% of the grade (it was 60%) and the live defence 25% (it was 20%). Passing is 70% overall, with at least 60% on the capstone rubric.
- Removed: the capstone slide `exit-check`, which only announced the check. Its hour goes to the defences and their questions; the agenda of the day, its heading and the `rubric` slide follow.
- Outcome 1: its evidence is now Labs 3.1, 3.2 and 4.1 with their closing questions, and the checkpoints `check-tokens` and `check-attention` of Day 3, in place of a diagram completed in the check.
- AI policy: the first attempts at Labs 1.2 and 3.2 stay without AI assistance; only the check leaves the sentence.
- Pre-work: `00_prework_arrays.ipynb` stays, as a self-check without marks.
- Notes on Days 1, 3 and 4 no longer refer to the check.

## 2027.6.0 (2026-12-20)

Corrections from a check of every figure against the lab results, and wording that left a second answer open. No key, outcome tag or lab result changed.

- Corrected: `recall-at-k` (day 3) and Lab 3.3 (section 3, check-yourself 2) said that every query has four relevant descriptions. 46 of the 50 do; four queries have one product, so two descriptions. Recall divides by each query's own count, as the lab code always did.
- Corrected: `check-wall` (day 3) names the causes the lab shows. After fix B, 11 of the 20 Arabic queries find nothing: four dialect, four synonym, three in the catalogue's own words. The Arabizi queries are in the mixed group. The first option no longer rests on the size of the gap, which 20 queries per group leave uncertain.
- Corrected: `how-customers-write` (day 3): short vowels cost two to three times the tokens, not three (1.75 times for GPT-2). `wrap-up` (day 3): Arabic costs 1.2 to 3 times as much, not "more".
- Notes: `remove-head` (day 2) separates 8.6 milliseconds per photograph in batches from the 35 milliseconds, one at a time, of the day 4 table; `language-wall` (day 3) points at the similarity slide correctly.
- Corrected: `labs/README.md` counts 830 logged generations, not 858.
- Bank, wording only (key unchanged): `q-token-02` option B.
- Layout: explanations and reasons of `check-conv`, `check-finetune` (day 2) and `check-attention` (day 3) are shorter, so the answered checkpoint fits its slide.

## 2027.5.0 (2026-12-20)

Questions in the trainer notes whose answer the room could already read, and one wrong statement.

- Notes: `tolerance-not-equality` (day 1) tells the rule its heading gives instead of asking for it; `split-the-number` (day 3) asks only for the step the session's outcomes do not name; `what-to-write-down` (day 3) asks why the cause is called "likely" instead of asking for parts already seen.
- Corrected: `what-decides` (day 4) says the best search "misses two relevant descriptions in three", not two searches in three. Recall at 5 of 0.335 is a share of descriptions; 25 of the 50 queries find nothing relevant (Lab 3.4).
- Corrected: Lab 4.4 reads recall at 5 of 0.335 the same way, in the text before the recommendation, the solution and the stored reference: two relevant descriptions in three are missed, not two searches in three.

## 2027.4.0 (2026-12-16)

Pacing pass: the course stands on its own, every term is introduced before it is used, and slides reveal in steps.

- Added: the course map (`course-map`, generated) after the day 1 agenda, and `course-assumes` (day 1, session 1), "What this course assumes you know": the three data sets, the gradient, the chain rule and the softmax, one line each, with where the depth is.
- Terms: `course.json` lists 68 terms; each has one `<dfn>` on the slide that introduces it, and no slide uses one earlier (`terms/*` checks). Recaps of earlier courses are callouts where the term is first needed: overfitting (`overfitting-gap`), recall and precision (`confusion-matrix`, whose column of per-class shares is now headed "Recall").
- Removed continuation wording: "You know this" and the "Recall · FN-105" and "Recall · AE-201" kickers; notes now say where the depth lives instead of "AE-201 taught". Pointers to other courses are small text (`when-finetuning-pays`) or notes, except on `what-next`.
- Plain words before names: the transformer map's stations (Cut, Vectors, Mixing, Scores, Choice), station 5 of `stations-four-five`, the previews on `what-you-keep` and the three `next` slides, and the day 1 card "Changed copies" (augmentation is named on day 2). Homographs: "Standardise" for the colour channels (day 2), "saved weights" for the supplied checkpoint, "cut-off" where a threshold appeared before day 4, "rescaling layers" in `block-and-stack`, "Instruct version" for the published chat variant before instruction tuning is named.
- Headings and kickers: kickers name the idea, not "What the lab measured" or "Concept"; result headings that gave away the slide's answer are questions or descriptions, with the claim in the last step (`mini-batches`, `regularisation-evidence`, `batches-by-class`, `batches-by-class-fix`, `results-table`, `confident-errors`, `recall-result`, `language-wall`, `two-fixes`, `greedy-decoding`, `eight-settings`, `ten-tasks`, `sigmoid-per-label`).
- Reveal: all content slides but a few pictures, maps and reference tables reveal in steps; predicted numbers come last, answer cells as table-cell fragments. Notes say what each press shows and what to ask before it.
- Names said where first used: backpropagation (`chain-rule-backwards`), the activation (`two-layer-network`), SGD (`optimiser-rule`). `block-and-stack` says what a skip connection does; `remove-head` separates frozen weights from evaluation mode.
- Lab numbers on slides ("(Lab 1.4)" and the like) moved to the notes.
- Labs, text only (sources and both notebook sets regenerated with `_tools/py2nb.py`): the setup check, Lab 1.2 check-yourself 2, Lab 1.3 carry-forward, Lab 2.1 stretch, Lab 2.4 and Lab 3.3 no longer use a term before its day (dropout, fine-tuned, pretrained, head, cosine similarity, threshold, embedding model, instruction-tuned).
- Bank, wording only (keys unchanged): `q-gradient-02` option B, `q-debug-06` option D, `q-normalise-01` prompt and misconception C.
- Pace: on-slide words per day 2,595, 2,468, 2,588 and 2,591 (from 2,560, 2,428, 2,579 and 2,594).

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
