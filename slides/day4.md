---
course: "Deep Learning and Generative AI Fundamentals"
code: "AE-202"
version: "2027.6.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-202/slides/day4.html"
---

# Deep Learning and Generative AI Fundamentals

## Day 4: Generation and model choice

How a language model chooses one token at a time, what tuning adds, which head and threshold a task needs, and how to choose a model

#### [day4#title] Generation and model choice

*SDAIA Academy · Deep Learning and Generative AI Fundamentals*

Day 4: How a language model chooses one token at a time, what tuning adds, which head and threshold a task needs, and how to choose a model

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-202

#### [day4#agenda] Generation and model choice

*Today*

- **Session 1 · Sampling mechanics**: Temperature, top-p and top-k at engineering depth, what makes a run repeatable, and how constrained decoding masks tokens
- **Session 2 · From base models to assistants**: What instruction tuning and preference tuning add to a base model, and what reasoning effort costs
- **Session 3 · Output heads, losses and thresholds**: Softmax or a sigmoid per label, the loss that goes with each, the weights a head costs, and thresholds set on the right scale from validation data
- **Session 4 · Choosing a model family**: Encoders, decoders, diffusion and vision-language models, open-weight against hosted, and a choice made from measurements

#### [day4#review-day3] Which sentence is safe in a README?

*Review · Day 3*

**Question:** Pairing each result with the product's other description took recall at 5 from 0.225 to 0.335 on 50 labelled queries. Which sentence claims no more?

- A. "Pairing fixed the model's cross-language search"
- B. "Pairing raised recall at 5 from 0.225 to 0.335 on the queries it was designed on; new queries will confirm it"
- C. "The search now serves Arabic and English customers equally well"
- D. "A larger embedding model would have done better still"

#### [day4#stations-four-five] Today: from the last vector to one chosen token

*The map, second half*

1. **1 · Tokens** Day 3
2. **2 · Embeddings** Day 3
3. **3 · Attention** Day 3
4. **4 · Scores** one per vocabulary token
5. **5 · Choice** one token is chosen

Station 4 is a head (session 3).

### Session 1: Sampling mechanics

#### [day4#s1] Sampling mechanics

*Session 1*

- Turn logits into probabilities at a given temperature and cut them with top-p or top-k
- Explain what a seed, greedy decoding and batching do to repeatability
- Apply a constrained-decoding mask and separate a valid answer from a right one

Course map: Day 4 of 4, session 1 of 4

#### [day4#one-token-at-a-time] A language model does not write a sentence; it scores the next token

*One token at a time*

1. **Read** all tokens so far, through every block
2. **Score** one number (a logit) for each of 151,936 tokens
3. **Choose** one token
4. **Append** and run the model again

Today: the choice step.

#### [day4#scores-to-probabilities] The scores for the first token of one product line

*What the lab loads*

| Item | Value |
| --- | --- |
| Co | 0.296 |
| " | 0.128 |
| Explore | 0.098 |

Shared among the 200 kept.

- The **softmax** turns scores into probabilities
- The lab keeps the 200 most likely: 0.92 of the whole
- A random draw by these probabilities is sampling; the settings act on the long, thin **tail**

#### [day4#temperature] Temperature divides the scores before the softmax

*Station 5*

```python
z = (logits - logits.max()) / t
p = np.exp(z) / np.exp(z).sum()
```

- The **order** never changes
- Below 1 the first tokens gain; above 1 the tail

| Temperature | First token | Of the 200: tokens for 90% |
| --- | --- | --- |
| 0.2 | 0.981 | 1 |
| 0.7 | 0.529 | 8 |
| 1.0 | 0.296 | 53 |
| 1.5 | 0.119 | 126 |

#### [day4#nucleus-sampling] Top-k keeps a fixed number of tokens; top-p keeps a share of the probability

*Station 5, cutting the tail*

- **top_k**: keep the k most likely tokens
- **top_p** (nucleus): keep the most likely until they hold `top_p`
- Then share the probability again among those kept, and draw

| Temperature | top_p 0.9 keeps, of 200 | top_k 40 keeps |
| --- | --- | --- |
| 0.7 | 8 | 40 |
| 1.0 | 53 | 40 |
| 1.5 | 126 | 40 |

> **Top-p adapts:** few tokens where the model is sure, many where it is not.

#### [day4#greedy-decoding] What repeats a run, and what still moves it?

*Repeatable, on one setup*

- Greedy decoding (temperature 0): the most likely token, no draw
- A **seed** fixes the draws: seed 7 twice gave one draft, seed 8 another
- In a padded batch of 8, scores moved up to 0.00007; no draft changed

- **Repeatable is not right.** At temperature 0, 25 of 100 drafts still broke a rule.

> **Write** "repeatable on this setup", never "deterministic".

#### [day4#constrained-decoding] Constrained decoding: a mask lets only valid answers through

*Forcing a format*

```python
masked = full(-inf)          # before each draw
masked[allowed] = scores[allowed]
```

"Which pattern? One word of eight", 50 queries.

| Reply | Valid | Right |
| --- | --- | --- |
| Free | 13 | 8 |
| Free, first pattern word found | 18 | 11 |
| Masked | 50 | 16 |

> **Valid, not right.** 40 of 50 masked answers were "diamond": the mask locked in the model's first-token habit.

#### [day4#eight-settings] Which change moved the numbers most?

*Sampling, measured*

| 100 drafts per setting | Words per draft | Over 20 words | Not English only | Break any rule |
| --- | --- | --- | --- | --- |
| Temperature 0 | 18.1 | 0.25 | 0.00 | 0.25 |
| Temperature 0.7 | 19.9 | 0.43 | 0.01 | 0.44 |
| Temperature 1.5 | 24.3 | 0.69 | 0.89 | 0.93 |
| Temperature 1.5, top_p 0.5 | 21.5 | 0.52 | 0.05 | 0.56 |
| Temperature 0.7, strict instruction | 11.2 | 0.01 | 0.02 | 0.05 |
| Temperature 1.5, strict instruction | 21.8 | 0.55 | 0.88 | 0.95 |

> **The instruction moved the numbers most:** it changes the scores; sampling only chooses among them.

#### [day4#check-sampling] Which change does the table support?

*Checkpoint*

**Question:** At temperature 0.7 with the plain request, 44 of 100 drafts break a rule. Which change do the measurements support first?

- A. Set the temperature to 0, so the output is fixed and correct
- B. Raise top_p to 1.0, so the model has more words to choose from
- C. Sample five drafts per product and keep the longest
- D. Keep temperature 0.7 and add the strict instruction

#### [day4#lab-4-1] Sampling mechanics

Lab 4.1 · 25 min

Apply temperature, top-p and top-k to a real next-token distribution, test what a seed and a batch change, mask the scores to allowed answers, then measure rule violations of a small model across eight settings.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D4_1_four_temperatures.ipynb)

- [ ] Temperature on a real distribution (5 min)
- [ ] Top-p and top-k by hand (4 min)
- [ ] Seeds, greedy decoding and batches (5 min)
- [ ] A constrained-decoding mask (6 min)
- [ ] Variation, length and rule violations (5 min)
- [ ] ✱ Stretch: Run the model yourself: five drafts at a temperature and seed of your choice, then the same five again

### Session 2: From base models to assistants

#### [day4#s2] From base models to assistants

*Session 2*

- Show what a chat template adds to a prompt
- Compare a base and an instruction-tuned model on the same tasks
- Make a base model do a task with a few-shot prompt

Course map: Day 4 of 4, session 2 of 4

#### [day4#base-model] A base model has learnt one thing: to continue text

*Where an assistant starts*

- **Pretraining**: predict the next token over vast amounts of text
- It knows much about language and the world
- It has no notion that a question is addressed **to it**

**Typed:** Write this in capital letters: wool rug

**Base model (weak example):** WoRlG rug

**Instruct version (good example):** WOOL RUG

#### [day4#chat-template] You type the same prompt; the two models do not read the same text

*What each model receives*

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of Saudi Arabia? Answer with one word.<|im_end|>
<|im_start|>assistant
```

- The chat template wraps your prompt in turns marked by special tokens
- The Instruct version continues it with an answer

#### [day4#instruction-tuning] Instruction tuning is more training on conversations, with nothing added to the network

*How Instruct is made*

1. **Base model** next-token training on text
2. **Instruction tuning** the same training, on instructions with good answers
3. **Preference tuning** pushed toward the answers people rated better

- Same architecture and weights: only their **values** change
- The model learns the turns, to answer, and to **end its turn**

#### [day4#ten-tasks] Ten small tasks: can the base model do them?

*Prompts, measured*

| Ten tasks, temperature 0, at most 40 new tokens | Right | Stopped by itself | Clean |
| --- | --- | --- | --- |
| Instruction-tuned, plain prompt | 7 of 10 | 9 of 10 | 7 of 10 |
| Base, plain prompt | 3 of 10 | 7 of 10 | 2 of 10 |
| Base, two solved examples first | 10 of 10 | 0 of 10 | 0 of 10 |

**Clean**: right, stopped, one line: a program can use it as it is.

#### [day4#few-shot-prompt] A few-shot prompt is a text whose most likely continuation is the answer

*Writing for a model that continues text*

```
Country: France
Capital: Paris

Country: Japan
Capital: Tokyo

Country: Saudi Arabia
Capital:
```

- Two solved examples, then the new case with the answer left open
- The examples fix the **format**: three tasks the Instruct version missed came out right

#### [day4#when-to-stop] Why did the base model run on after the answer?

*The other half of an answer*

- prompt ends: Country: Saudi Arabia / Capital:
- answer: Riyadh
- runs on: Country: South Korea / Capital: Seoul / Country: Thailand / Capital: Bangkok / Country: Turkey ...

- Generation ends at an **end token** or the token limit
- After two examples, the likeliest continuation is a third
- The caller sets a **stop sequence**

#### [day4#preference-tuning] Preference tuning shapes how an assistant behaves, not what it knows

*Behaviour, not knowledge*

- People, or a model trained on their ratings, compare answers; the model moves toward the preferred
- Tone, refusals and "I don't have that information" come from here

- **It adds no facts.** A learnt habit of declining is not knowledge of what the model knows: made-up answers survive it.

#### [day4#reasoning-effort] Reasoning effort buys quality on hard tasks, paid in tokens and time

*Thinking costs tokens*

- Some models write **reasoning tokens** first; a setting says how many
- Each is one run of the model, like any token
- They help multi-step problems; a one-word extraction gains nothing

- **In the week's numbers.** At 3 tokens a second, 300 reasoning tokens are over a minute.

#### [day4#check-base] How do you get an answer out of a base model?

*Checkpoint*

**Question:** "Which colour is this product? Answer with one word." sent to the base model at temperature 0 gives nothing useful. The model must stay. What should change?

- A. Write two solved examples, leave the new answer open, keep the first line
- B. Lower the temperature further
- C. Put "You are a helpful assistant" in front of the question
- D. Raise the limit of new tokens

#### [day4#lab-4-2] Base against instruction-tuned

Lab 4.2 · 25 min

Compare a base model and an instruction-tuned model of the same size on ten tasks, then rescue the base model with a few-shot prompt.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D4_2_base_and_instruct.ipynb)

- [ ] What each model receives (5 min)
- [ ] Ten tasks, scored by code (8 min)
- [ ] A few-shot prompt for the base model (7 min)
- [ ] Where the two still differ (5 min)
- [ ] ✱ Stretch: Write the few-shot prompt for an eleventh task

### Session 3: Output heads, losses and thresholds

#### [day4#s3] Output heads, losses and thresholds

*Session 3*

- Match the output and the loss to single-label, multi-label and numeric targets
- Count the weights of an averaged and a flattened head
- Apply a threshold on the right scale and choose one per label from validation data

Course map: Day 4 of 4, session 3 of 4

#### [day4#every-network-ends-in-a-head] The last layer and the loss decide what is asked

*The head states the question*

| Each example has | Last layer gives | Read with | Loss |
| --- | --- | --- | --- |
| One pattern of eight (the pattern classifier) | 8 scores | softmax | cross-entropy |
| Any number of motifs | 8 scores | a sigmoid per motif: a probability each | binary cross-entropy: one per yes or no |
| A width in centimetres | 1 number | nothing | squared or absolute error |
| The next token (the description drafter) | 151,936 scores | softmax | cross-entropy |

#### [day4#head-average-or-flatten] Average or flatten the last map: count the layer that follows

*Count before you train*

| Network, last map, 8 outputs | Average, then linear | Flatten, then linear |
| --- | --- | --- |
| Swatch network, 32 × 6 × 6 | 264 | 9,224 (66% of all weights) |
| ResNet-18 on a two-panel piece, 512 × 2 × 4 | 4,104 | 32,776 |

> **Count it.** Flatten: channels × height × width inputs; average: channels. Flattened, the head takes one image size: a 64 × 64 panel (512 × 2 × 2) fails.

#### [day4#several-labels] A rug with stripes and stars needs a yes or no for each motif

*One label or several*

| Motif | Score | Softmax | Sigmoid |
| --- | --- | --- | --- |
| stripe | 2.4 | 0.55 | 0.92 |
| star | 2.0 | 0.37 | 0.88 |
| wave | −0.4 | 0.03 | 0.40 |
| five others | −2.6 to −0.8 | 0.02 or less | 0.07 to 0.31 |
| Sum |  | 1.00 | 3.01 |

- A multi-label target lists each piece under **every** motif it carries
- Softmax motifs share one unit: only stripe passes 0.5
- A sigmoid per motif answers eight questions

#### [day4#sigmoid-per-label] Measured: does a softmax head ever list both motifs?

*The head for several labels*

```python
head = nn.Linear(512, 8)    # the same layer
loss = F.binary_cross_entropy_with_logits(
    head(f), Y)             # Y: (N, 8) of 0 and 1
tags = torch.sigmoid(head(f)) > 0.5
```

| 600 test pieces | Softmax | Sigmoid |
| --- | --- | --- |
| Both motifs found, two-motif pieces | 0.000 | 0.326 |
| Recall of all motifs | 0.424 | 0.678 |
| Training loss, and its floor | 0.572 ≥ 0.419 | 0.125 ≥ 0 |

#### [day4#logits-or-probabilities] A threshold, the cut-off for a yes, sits on one scale: name it

*Which scale?*

| Probability | Logit |
| --- | --- |
| 0.10 | −2.20 |
| 0.50 | 0 |
| 0.62 | 0.50 |
| 0.90 | 2.20 |

- p = σ(z), so p > t exactly when z > ln(t / (1 − t))
- `logits > 0.5` is p > 0.62: **136 of 4,800** decisions change
- Recall 0.678 → 0.628, and no error message

> **Same order, new cut.** A temperature keeps the ranking and moves every probability.

#### [day4#threshold-per-label] Choose each threshold on validation data; check once on test

*One threshold per label*

| Motif | Threshold for recall ≥ 0.90 | Test recall | Test precision | At 0.5: recall, precision |
| --- | --- | --- | --- | --- |
| stripe | 0.95 | 0.91 | 0.98 | 0.98, 0.98 |
| chevron | 0.10 | 0.94 | 0.42 | 0.61, 0.65 |
| wave | 0.30 | 0.80 | 0.54 | 0.65, 0.60 |
| all eight | 0.05 to 0.95 | 0.88 | 0.46 | 0.68, 0.71 |

> **A threshold is fitted:** wave aimed at 0.90 and reached 0.80.

#### [day4#read-the-loss-log] Read the loss log before you read the code

*The week's faults in one table*

| What the log shows | Likely cause |
| --- | --- |
| Every batch near ln 8 = 2.08 from the start | Inputs and labels paired wrongly |
| Saw-tooth: falls, jumps, falls again | Batches sorted by class, never shuffled |
| Multi-label loss stuck near 0.4 to 0.7 | Softmax on pieces with several labels |
| Falls slowly, probabilities oddly flat | Softmax applied before cross-entropy |

#### [day4#check-heads] What does "scores > 0.9" do?

*Checkpoint*

**Question:** Validation chose a probability threshold of 0.9 for stripe. The service tags stripe when the head's raw `scores > 0.9`. What happens?

- A. Nothing changes, because the sigmoid keeps the order of the scores
- B. Stripe is never tagged, because logits stay between 0 and 1
- C. Stripe is tagged from a probability of 0.71: more tags, higher recall, lower precision
- D. The head was trained wrongly: its loss needs probabilities

#### [day4#lab-4-3] Heads, losses and thresholds

Lab 4.3 · 25 min

Put a softmax head and a sigmoid head on the same frozen image features of two-motif pieces, count their weights, correct a threshold applied to logits, and choose one threshold per motif for a recall floor.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D4_3_heads_and_thresholds.ipynb)

- [ ] Count two heads before you train (4 min)
- [ ] Softmax or one sigmoid per motif (7 min)
- [ ] Logits or probabilities at threshold time (5 min)
- [ ] One threshold per motif from validation data (6 min)
- [ ] Match the head to the task (3 min)
- [ ] ✱ Stretch: Train the sigmoid head on batches sorted by motif and read the loss log

### Session 4: Choosing a model family

#### [day4#s4] Choosing a model family

*Session 4*

- Match a model family to a task
- Apply licence and data constraints before comparing quality
- Justify a model choice with measured quality, size, latency and cost

Course map: Day 4 of 4, session 4 of 4

#### [day4#families] The family follows from what goes in and what must come out

*Model families*

| Family | Reads | Produces | This week |
| --- | --- | --- | --- |
| Convolutional network | An image | A class or a feature vector | Pattern classifier: ResNet-18, 11.7 million weights |
| Encoder | A text | One vector, or a label | Catalogue search: multilingual-e5-small, 118 million |
| Decoder | A text | The next token, again and again | Description drafter: Qwen2.5-0.5B, 494 million |
| Diffusion model | Noise and a text | An image | Not used |
| Vision-language model | Images and text | Text | Shortlisted, not measured |

> **Start from the task:** only drafting needs generation.

#### [day4#diffusion-models] One makes images by removing noise; one reads images as tokens

*Two more families*

- **Diffusion model.** From noise, a network predicts and removes noise, tens of times, guided by text. Illustrations, never a real product.
- **Vision-language model.** An image encoder gives a vector per patch, read beside the text tokens. For the pattern classifier: not measured; photographs would leave the server.

#### [day4#size-and-latency] Size and latency of the week's three models

*What the week measured*

| One request on a laptop processor | File | Latency |
| --- | --- | --- |
| Small convolutional network | 0.1 MB | 1.9 ms |
| ResNet-18, one photograph | 45 MB | 35 ms |
| multilingual-e5-small, one query and the search | 470 MB | 39 ms |
| Qwen2.5-0.5B, one product line of 19 tokens | 990 MB | 6,500 ms |

- An encoder runs **once** per request; a decoder once per token

#### [day4#licences-and-provenance] Which licence does each size carry, and what was it trained on?

*May we use it?*

| Model | Licence of the weights | For a shop |
| --- | --- | --- |
| multilingual-e5-small | MIT | Yes |
| Qwen2.5-0.5B-Instruct, Qwen2.5-7B-Instruct | Apache 2.0 | Yes |
| Qwen2.5-3B-Instruct | A research licence of its own | No |
| ResNet-18, ImageNet weights | BSD 3-Clause | Sign-off: ImageNet's terms name non-commercial research |

> **What goes wrong.** "Same family, same licence." One size can carry other terms.

#### [day4#screen-then-compare] Screen first, compare second, then write two lines

*The method*

1. **1 · Screen** licence, data, size, latency
2. **2 · Compare** quality against the simpler alternative, and cost
3. **3 · Justify** "because" with numbers; "but" with the risk

- Quality comes **after** the screen
- Open weights, a file you run yourself, keep data and version; hosted is larger, paid per token, and data leaves

#### [day4#what-decides] In each use case something other than the top score decides

*The table you fill*

| Use case | Eligible options and their quality | What decides |
| --- | --- | --- |
| **Pattern classifier** · test accuracy | From scratch 0.476 · frozen features 0.774 · fine-tuned 0.788 | 14 of 1,000 photographs separate the top two |
| **Catalogue search** · recall at 5 | Keywords 0.175 · embeddings 0.225 · paired by product 0.335 | The best misses two relevant descriptions in three |
| **Description drafter** · drafts breaking no rule | Template 1.00 · small model 0.56 · strict instruction 0.95 | Template lines all read alike |

> **Keep the row without a model:** the simpler alternative.

#### [day4#check-choice] What is the first reply?

*Checkpoint*

**Question:** A colleague proposes Qwen2.5-3B-Instruct for the description drafter: "six times the weights, same family, better lines". What do you say first?

- A. "Let us measure its drafts first, then decide"
- B. "Licence first: this size has a research licence, unlike its siblings, so a shop may not use it"
- C. "Same family as our Apache 2.0 model, so only size needs checking"
- D. "A larger model is too slow for us; no need to look further"

#### [day4#lab-4-4] The model-choice table

Lab 4.4 · 25 min

Fill a model-choice table for three cooperative use cases from supplied lab measurements of latency, size and quality and each model's licence, then choose the capstone task.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D4_4_model_choice.ipynb)

- [ ] Read the shortlist and the measurements (4 min)
- [ ] Licence and data constraints first (5 min)
- [ ] Quality, size, latency and cost per use case (8 min)
- [ ] Two lines of justification each (5 min)
- [ ] Choose the capstone task (3 min)
- [ ] ✱ Stretch: Change one constraint and see which choice flips

#### [day4#capstone-brief] One small model for one use case, built alone and defended live

*Tomorrow*

- **Pattern classifier.** Eight patterns from photographs, against the small network from scratch.
- **Catalogue search.** A bilingual search, against keyword search.
- **Description drafter.** Product lines under rules, against a sentence template.

- A **public repository** with a README: curves, test results, the simpler alternative, latency, licences
- Defend eight minutes, answer four; change **one hyperparameter live**: a setting you chose, such as the learning rate

#### [day4#wrap-up] Three things to keep

*Day 4 · wrap-up*

- **Generation is a draw.** Temperature and top-p shape the draw; a mask fixes the format, not the truth.
- **The head states the question.** Softmax for one label, a sigmoid per label for several; thresholds from validation, on a stated scale.
- **Screen, compare, justify.** Licence and data first, then measured quality against the simpler alternative.

#### [day4#next] Capstone day

*Next*

Build your model, write the README, and defend one curve or one failure the assessor chooses.
