---
course: "Deep Learning and Generative AI Fundamentals"
code: "AE-202"
version: "2027.6.0"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-202/"
---

# Deep Learning and Generative AI Fundamentals

Train, debug, adapt and measure small deep learning and generative models, and choose a model family with evidence

Participants go from tensors to a working generative model and learn what each layer of the stack does. For a fictional crafts cooperative they write a training loop by hand, debug a network that will not learn, adapt a pretrained image model to synthetic textile images, implement attention for a toy sequence, build bilingual semantic search with sentence embeddings, and generate text with a small open-weight model while varying sampling settings. They finish by comparing model families on quality, size, latency, licence and cost for three of the cooperative's use cases.

- **Audience:** Practitioners. Graduates and early-career developers who have completed the FN courses or passed the placement test, and software engineers moving into AI work.
- **Prerequisites:** AE-201 Machine Learning Foundations and Model Evaluation; FN-103 Mathematics for Machine Learning: Vectors, Gradients and Probability; Multiplies matrices and computes a derivative with the chain rule; Has trained and evaluated a model with a train, validation and test split
- **Case study:** A cooperative of weavers and basket makers: A fictional cooperative of weavers and basket makers that sells through one online shop (the case organisation). Participants build three small models for it: the pattern classifier, which names the pattern of a textile from a photograph; the catalogue search, which finds products in the bilingual catalogue; and the description drafter, a small open-weight language model that drafts one product line. All data is synthetic and drawn from fixed seeds: 8,000 textile-pattern images in eight classes with planted near-duplicates and wrong labels, 4,000 Arabic and English product descriptions with 50 labelled queries, and logged runs of two small open-weight language models.

## Outcomes

- LO1 (Awareness): Explain how a transformer turns input tokens into next-token probabilities, naming the role of embeddings, attention, the context window and sampling, given an annotated architecture diagram with five blanks and two generated outputs
- LO2 (Applied): Implement a training loop with a loss, an optimiser, mini-batches and validation checks, and use it to train a small network, given a tensor library, synthetic image tensors and a starter script with no training code
- LO3 (Applied): Apply a debugging checklist to a network whose loss does not fall and correct each fault found, given a training script with three seeded faults in the loss input, the learning rate and data shuffling
- LO4 (Applied): Use transfer learning to adapt a pretrained image model to a new label set with little data, and measure the improvement over training from scratch, given 800 labelled textile images in eight classes and a laptop CPU time budget
- LO5 (Applied): Use sentence embeddings to build and test a bilingual semantic search over product descriptions, given 4,000 Arabic and English descriptions and 50 labelled queries
- LO6 (Applied): Measure how temperature, nucleus sampling, the seed and a constrained-decoding mask change the outputs of a small open-weight language model, given a locally run model, its next-token scores and 20 fixed prompts sampled five times each
- LO7 (Performance): Evaluate model families for three stated use cases on quality, size, latency, licence terms and cost, and recommend one per use case, given a supplied shortlist of open-weight and hosted models and results measured in the labs
- LO8 (Applied): Choose the output head, the loss and the decision threshold for single-label, multi-label and numeric targets, and count the weights of a head, given frozen image features, a validation set and a stated recall floor

## Day 1: Tensors and training

From a tensor to a network that learns, and what to do when it does not

#### [day1#title] Tensors and training

*SDAIA Academy · Deep Learning and Generative AI Fundamentals*

Day 1: From a tensor to a network that learns, and what to do when it does not

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-202

#### [day1#agenda] Tensors and training

*Today*

- **Session 1 · Tensors, shapes and gradients**: What a tensor is, how shapes combine, and how a gradient flows back through a computation
- **Session 2 · Writing the training loop**: The five lines every training step has, and the validation pass that tells you whether they worked
- **Session 3 · Learning rates, batches and regularisation**: How the learning rate, the batch size, dropout and weight decay change a learning curve, and when to stop
- **Session 4 · When training goes wrong**: A checklist for a loss that does not fall, starting with the cheapest test

#### [day1#course-map] The course at a glance

*Deep Learning and Generative AI Fundamentals*

#### [day1#case-study] One cooperative, three small models

*The case study*

- **The pattern classifier.** Names the pattern in a photograph. Days 1 and 2.
- **The catalogue search.** Searches 4,000 Arabic and English descriptions. Day 3.
- **The description drafter.** A small language model that writes one product line. Day 4.

> **A fictional cooperative of weavers and basket makers.** All data is synthetic. You are its junior machine learning engineer.

#### [day1#what-you-keep] Each day removes one layer of magic

*The week*

1. **Day 1**: Tensors and training (the loop, by hand)
2. **Day 2**: Vision and transfer (800 labels are enough)
3. **Day 3**: Transformers and embeddings (text as numbers, and a search)
4. **Day 4**: Generation and model choice (writing text, choosing a model)

### Session 1: Tensors, shapes and gradients

#### [day1#s1] Tensors, shapes and gradients

*Session 1*

- Predict the shape of a result before running the code
- Compute the gradients of a two-layer network with the chain rule
- Check a hand-computed gradient against automatic differentiation

Course map: Day 1 of 4, session 1 of 4

#### [day1#course-assumes] What this course assumes you know

*Before we start*

- A model is fitted on the training set, tuned on the validation set, and scored once on the test set.
- A gradient says, for each weight, how fast the loss rises when that weight grows.
- The chain rule multiplies the local derivatives along a computation: how its output changes with its input.
- The softmax turns a row of scores into probabilities: each positive, together adding up to 1.

Depth: AE-201, FN-103 and the pre-work notebook.

#### [day1#tensor-is-array] A tensor is an array with a shape, a number format and a device

*The data structure*

- **Shape**: how many axes, how long each one is
- **Number format**: 32-bit floats by default
- **Device**: the processor or a graphics processor
- It can **remember how it was computed**

```python
X.shape    # torch.Size([4, 576])
X.dtype    # torch.float32
X.device   # cpu
W1.requires_grad   # True
```

> **At the cooperative.** Four grey swatches of 24 by 24 pixels: shape `(4, 576)`.

#### [day1#swatches] Eight patterns, laid straight on the sorting table

*Today's data*

Figure: 4,000 synthetic swatches: 3,000 to train, 500 to validate, 500 to test.

#### [day1#shapes-first] Predict the shape before you run the line

*Shapes*

| Operation | Shapes in | Shape out |
| --- | --- | --- |
| `X @ W1` | (4, 576) and (576, 5) | (4, 5) |
| `X @ W1 + b1` | (4, 5) and (5,) | (4, 5) |
| `X.mean(axis=0)` | (4, 576) | (576,) |
| `X.mean(axis=1, keepdims=True)` | (4, 576) | (4, 1) |
| `X - X.mean(axis=1)` | (4, 576) and (4,) | an error |

> **What goes wrong.** Most deep learning bugs are shape bugs that raise no error and train on nonsense.

#### [day1#broadcasting-rule] Broadcasting: shapes align from the right; a size of 1 stretches

*When shapes differ*

- **Works.** `(4, 576)` with `(576,)`: the last axes match, the vector is repeated over the 4 rows.
  `(4, 576)` with `(4, 1)`: the 1 stretches over the 576 columns.
- **Fails, or worse.** `(4, 576)` with `(4,)`: 576 against 4, an error.
  `(4,)` with `(4, 1)`: no error, a `(4, 4)` table nobody asked for.

> **Habit.** Print `.shape` after every new line until the shapes are boring.

#### [day1#two-layer-network] Two layers: multiply, bend, multiply, compare

*The network of today*

1. **Input** X: (N, 576)
2. **Layer 1** z1 = X W1 + b1, then the activation relu: negatives to 0
3. **Layer 2** z2 = h W2 + b2: eight scores
4. **Loss** softmax, then −log p of the true class

- The eight raw scores are the logits; the softmax turns them into probabilities
- Cross-entropy is the mean of −log p(true class): 0 when certain and right, ln 8 = 2.08 when guessing among eight

#### [day1#chain-rule-backwards] The backward pass (backpropagation) is the chain rule, one local step at a time

*Gradients*

1. Softmax with cross-entropy: `dz2 = (p − onehot) / N`
2. Linear layer: `dW = a.T @ dz`, `db = dz.sum(0)`
3. Pass back: `da = dz @ W.T`
4. Relu: the gradient passes where `z1 > 0`

- **One rule to check everything.** A gradient has the shape of its weight: `dW1` is `(576, 5)` because `W1` is.

#### [day1#autograd-graph] The library records the forward pass and replays it backwards

*Gradients by the library*

```python
W1 = torch.tensor(w1, requires_grad=True)
z2 = torch.relu(X @ W1 + b1) @ W2 + b2
loss = F.cross_entropy(z2, y)
loss.backward()
W1.grad.shape     # (576, 5)
```

- Each operation adds a node to a **graph**
- `backward()` applies the local rules from the loss back: automatic differentiation (autograd)
- Gradients **add up** in `.grad` until cleared

**1e-16** largest gap between hand and autograd in 64-bit numbers

#### [day1#check-shapes] Which gradient is right?

*Checkpoint*

**Question:** A layer computes `z = a @ W + b` with `a` of shape (32, 64) and `W` of shape (64, 8). You have `dz`, the gradient of the loss with respect to `z`. Which line gives the gradient for `W`?

- A. `dz @ W.T`
- B. `a @ dz`
- C. `a.T @ dz`
- D. `dz.sum(axis=0)`

#### [day1#lab-1-1] A gradient by hand and by autograd

Lab 1.1 · 25 min

Compute the gradients of a two-layer network by hand in NumPy and with automatic differentiation, and compare the numbers.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D1_1_gradient_by_hand.ipynb)

- [ ] Shapes and broadcasting on a batch of swatches (5 min)
- [ ] The forward pass by hand (5 min)
- [ ] The backward pass with the chain rule (8 min)
- [ ] Automatic differentiation and the comparison (4 min)
- [ ] Number formats: 32 and 64 bits (3 min)
- [ ] ✱ Stretch: Check one weight with a finite difference

### Session 2: Writing the training loop

#### [day1#s2] Writing the training loop

*Session 2*

- Write a training step: forward, loss, backward, update
- Draw mini-batches from a shuffled training set
- Measure validation loss and accuracy without gradients

Course map: Day 1 of 4, session 2 of 4

#### [day1#five-lines] Every training step is the same five lines

*The training step*

```python
logits = model(xb)                  # 1 forward
loss = F.cross_entropy(logits, yb)  # 2 loss
optimiser.zero_grad()               # 3 clear old gradients
loss.backward()                     # 4 backward
optimiser.step()                    # 5 update the weights
```

> **From this network to a language model**, the five lines stay; the model, the data and the loss change.

#### [day1#what-loss-receives] Cross-entropy takes logits, not probabilities

*The loss*

- `F.cross_entropy` applies the softmax itself, in a numerically safe way
- Its inputs: raw scores of shape (N, classes) and class numbers of shape (N,)
- Give it probabilities and it applies a second softmax: **no error, a loss that cannot reach zero**

**1.27** the loss of a perfect prediction when softmax is applied twice

#### [day1#optimiser-rule] The optimiser is the rule that turns a gradient into a step

*From gradient to step*

- **Gradient descent (SGD).** `w = w − lr × grad`: a step against the gradient. The learning rate, lr, is the step size.
- **Adam.** Scales each step by running averages of the gradient and its square. A rate of 0.001 works on most small problems.

#### [day1#mini-batches] How many swatches per step?

*Batches*

- All 3,000 swatches per step: an exact gradient, one update per pass
- A mini-batch of 32 swatches per step: a noisy, cheap gradient, **94 updates per pass**
- An epoch is one pass over the training set; shuffle before each

> **What goes wrong.** Inputs shuffled without their labels leave nothing to learn.

#### [day1#validation-pass] The validation pass measures and must not learn

*Validation*

```python
model.eval()
with torch.no_grad():
    logits = model(Xva)
    loss = F.cross_entropy(logits, yva)
    acc = (logits.argmax(1) == yva)
          .float().mean()
```

- `eval()`: evaluation mode, where some layers (session 3) switch to their test behaviour
- `no_grad()`: no graph is recorded, saving memory and time
- Once per epoch, on data the training step never sees

#### [day1#reference-curves] Both losses fall together, from chance towards zero

*What a healthy run looks like*

Figure: Training and validation loss of the reference run over 12 epochs. Both start at chance, 2.08, and fall together to about 0.7; the validation loss stays just under the training loss.

37,448 weights, Adam at 0.001, batches of 32. Validation loss from 1.99 to 0.70.

**0.79** validation accuracy after 12 epochs; chance is 0.125

#### [day1#tolerance-not-equality] Two correct runs differ; say by how much they may

*Reproducibility*

- Another batch order or seed gives a different path to a similar place
- Fix the seed to repeat **your** run; state a tolerance to compare with **another**
- Keep each curve as a file, with its settings

> **Experiment tracking** (MLflow, TensorBoard) keeps one record per run: settings, curves, code version.

#### [day1#check-zero-grad] The curve that jumps

*Checkpoint*

**Question:** The junior engineer's loop runs. The training loss falls for a few steps, then swings wildly and grows. The step has four lines: forward, loss, `loss.backward()`, `optimiser.step()`. What is the most likely cause?

- A. Gradients from earlier steps are still added to each new one
- B. The model was never put in evaluation mode
- C. The batches were not shuffled between epochs
- D. The batch size of 32 is too small for this network

#### [day1#lab-1-2] The training loop

Lab 1.2 · 25 min

Write a training loop with batching, a loss and an optimiser for the textile swatches and plot the loss curves against the reference.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D1_2_training_loop.ipynb)

- [ ] Mini-batches from a shuffled order (4 min)
- [ ] Model, loss and optimiser (4 min)
- [ ] The training step (7 min)
- [ ] The validation pass (5 min)
- [ ] Curves against the reference (5 min)
- [ ] ✱ Stretch: Replace your batching with a library data loader

### Session 3: Learning rates, batches and regularisation

#### [day1#s3] Learning rates, batches and regularisation

*Session 3*

- Recognise a learning rate that is too low or too high from its curve
- Explain what dropout and weight decay change
- Choose a stopping epoch from the validation curve

Course map: Day 1 of 4, session 3 of 4

#### [day1#learning-rate-first] Tune the learning rate first: it decides whether anything else matters

*The learning rate*

Figure: Validation loss over eight epochs at three learning rates. At 0.001 the loss stays flat at chance, 2.08. At 0.1 it falls steadily to 1.23. At 3.0 it jumps between 2.4 and above 4.

- **0.001**: flat at 2.08, accuracy 0.11. Too low: the weights barely move
- **0.1**: falls to 1.23, accuracy 0.62. Usable
- **3.0**: between 2.4 and 12. Too high: every step overshoots

#### [day1#sweep-powers-of-ten] Sweep powers of ten, read curves, then refine

*How to search*

1. **1 · Coarse** 0.001, 0.01, 0.1, 1: a few epochs each
2. **2 · Read** too low, usable or too high, from the validation curve
3. **3 · Refine** two or three values around the best one

- Change **one setting at a time**, from the same starting weights
- A larger batch gives a less noisy gradient and often tolerates a larger rate

#### [day1#overfitting-gap] The gap between the two losses is what the network memorised

*Memorising*

> **Recap.** Overfitting: a model fits its training examples, noise included, better than it fits new data.

- Training loss keeps falling while the network has capacity to spare
- Validation loss stops when the rest is **particular to the training examples**
- The gap grows with a larger network, less data, more epochs

> **At the cooperative.** 400 swatches, 256 hidden units (layer 1's outputs), 60 epochs: training loss 0.52, validation loss 0.95, a gap of 0.43.

#### [day1#dropout-weight-decay] Regularisation makes memorising harder

*Against memorising*

- **Dropout.** In training, each hidden unit is switched off with probability p at every step. Off in evaluation mode.
- **Weight decay.** Every step pulls each weight a little towards zero.
- **Changed copies.** A flipped or shifted image that keeps its label. Day 2.

> **What goes wrong.** Validating with dropout still on. `model.eval()` prevents it.

#### [day1#regularisation-evidence] What did dropout and weight decay change?

*Regularisation, measured*

| 400 swatches, 60 epochs | Training loss | Validation loss | Gap | Validation accuracy |
| --- | --- | --- | --- | --- |
| Plain | 0.52 | 0.95 | 0.43 | 0.64 |
| Dropout 0.5 | 0.86 | 1.05 | 0.19 | 0.68 |
| Weight decay 0.001 | 0.60 | 0.93 | 0.33 | 0.64 |
| All 3,000 swatches, 12 epochs | 0.73 | 0.70 | 0 | 0.79 |

> **The gap shrank; the validation loss hardly moved.** Regularisation stops a network from flattering itself. It does not replace missing data.

#### [day1#early-stopping] Keep the weights of the best validation epoch

*When to stop*

- Save the weights whenever the validation loss improves
- **Patience**: stop after this many epochs without an improvement
- This is early stopping: the epoch is chosen on **validation** data; the test set is used once

> Patience 3 keeps epoch 43 (loss 0.98); patience 10 keeps epoch 58 (0.93).

#### [day1#curve-reading-table] Four shapes cover most of what a curve can tell you

*Reading curves*

| What you see | Likely meaning | First thing to try |
| --- | --- | --- |
| Both losses flat at chance | Rate far too low, or no signal reaches the network | Overfit one batch (session 4) |
| Loss jumps, grows or becomes "nan" | Rate too high | Divide the rate by 10 |
| Training falls, validation rises | Overfitting | Stop earlier, more data, regularise |
| Both fall slowly and are still falling | Not finished, or rate a little low | More epochs, or a rate 3 times larger |

#### [day1#check-curve] What would you change first?

*Checkpoint*

**Question:** A network with 256 hidden units trains on 400 swatches. After 60 epochs the training loss is 0.20 and still falling; the validation loss reached 0.93 at epoch 35 and is now 1.10. Which change addresses what the curves show?

- A. Raise the learning rate so that training converges faster
- B. Add a second hidden layer of 256 units
- C. Train for 60 more epochs until the training loss is near zero
- D. Keep the weights of epoch 35 and get more labelled swatches

#### [day1#lab-1-3] Three learning rates and dropout

Lab 1.3 · 25 min

Run the same model at three learning rates, then with and without dropout on a small training set, and read the curves.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D1_3_learning_rates_dropout.ipynb)

- [ ] Three learning rates, one model (8 min)
- [ ] Read the three curves (4 min)
- [ ] Dropout and weight decay on 400 swatches (8 min)
- [ ] The early-stopping epoch (5 min)
- [ ] ✱ Stretch: Repeat one run with batches of 8 and of 256

### Session 4: When training goes wrong

#### [day1#s4] When training goes wrong

*Session 4*

- Run an overfit-one-batch test and say what its result rules out
- Find a fault in the loss input, the learning rate and the data order
- Keep a debugging log that another engineer can follow

Course map: Day 1 of 4, session 4 of 4

#### [day1#silent-failure] A broken training script usually runs without an error

*Why this is hard*

- Ordinary code fails loudly: an exception, a line number
- Training code fails quietly: **a worse number**
- Faults stack and hide each other: use tests with a **known right answer**

- log: epoch 1 · train loss 2.130 · val loss 65.4 · val acc 0.124
- log: epoch 2 · train loss 2.148 · val loss 67.3 · val acc 0.126
- log: epoch 3 · train loss 2.149 · val loss 31.9 · val acc 0.128

#### [day1#overfit-one-batch] First, make the network memorise one batch

*The cheapest test*

- Train on 16 examples alone for a few hundred steps
- A healthy model, loss and optimiser drive the loss **towards zero**
- Seconds, with a known right answer

- **It fails.** The fault is in the model, the loss or the update. More data will not help.
- **It passes, and full training still fails.** Those three work. Look at what reaches them: the data pipeline.

#### [day1#checklist] Five checks, from cheap to expensive

*The checklist*

1. **Run as found** and write down the numbers: is the loss at chance, above it, "nan"?
2. **Overfit one batch**
3. **Check the loss on a known case**: a perfect prediction must cost about 0
4. **Sweep the learning rate** on the one-batch test, in powers of ten
5. **Test the pipeline**: does every input still travel with its own label?

> **One change at a time, one log line each:** what you tested, saw and changed.

#### [day1#stacked-faults] The loss input is fixed: does the test pass now?

*Stacked faults*

| State of the script | One-batch loss after 300 steps | Verdict |
| --- | --- | --- |
| As found | 134.2 | Fails |
| Loss input fixed, rate still 30 | 4.4 | Fails: another fault |
| Loss input fixed, rate 0.1 | 0.08 | Passes |

> **What goes wrong.** Undoing a correct fix because the curve did not improve. Keep it when its own check passes, and look for the next fault.

#### [day1#pipeline-test] Tag every row and see whether the pairs survive

*The data pipeline*

```python
tag = torch.arange(40)
X = tag.float().unsqueeze(1)
for xb, yb in make_batches(X, tag, 8, g):
    assert torch.equal(
        xb.squeeze(1).long(), yb)
```

- Give the pipeline inputs that **are** their labels
- Any batch where they differ is a pipeline bug

**2.08 → 1.23** validation loss with two fixes, then with the third (the data order), 8 epochs

#### [day1#batches-by-class] Read this batch log: what is wrong with the data?

*Reading a batch log*

- batch 1: 32 stripes · loss 1.98
- batch 11: 32 stripes · loss 0.51
- batch 13: 32 chevrons · loss 4.35
- batch 23: 32 chevrons · loss 1.37
- epoch 3: val acc 0.14 · 90% of validation swatches called "dot"

- Swatches stored class by class, never shuffled: **87 of 94 batches hold one class**
- Each class starts high and falls: the network learns "say chevron", and the next class punishes it
- Broken pairs look different: every batch loss stays near ln 8

#### [day1#batches-by-class-fix] Which shuffle fixes it?

*The fix*

| Same swatches, same network, 3 epochs | Classes per batch | Validation accuracy |
| --- | --- | --- |
| Stored order, class by class | 1.07 | 0.14 |
| One-class batches, taken in a new order each epoch | 1.07 | 0.22 |
| Swatches in a new random order each epoch | 7.84 | 0.52 |

> **Shuffle the examples, not the batches.** Then print the labels of the first three batches: a representative batch looks like the whole training set, most classes in about their usual shares.

#### [day1#check-one-batch] Where is the fault?

*Checkpoint*

**Question:** The junior engineer trains a classifier on ten product categories. On 16 examples the loss reaches 0.02 in 200 steps. On the full training set it stays at 2.30 for 20 epochs, at every learning rate he tries. Where should he look first?

- A. At the size of the network: it cannot hold ten categories
- B. At the data pipeline: inputs and labels no longer match
- C. At the loss function: it cannot reach zero
- D. At the learning rate: it needs a finer sweep

#### [day1#lab-1-4] Three faults in a training script

Lab 1.4 · 25 min

Find three seeded faults in a broken training script, starting with an overfit-one-batch test, and log each fix.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D1_4_three_faults.ipynb)

- [ ] Run the broken script and read its log (3 min)
- [ ] The overfit-one-batch test (6 min)
- [ ] Fault in the loss input (5 min)
- [ ] Fault in the learning rate (4 min)
- [ ] Fault in the data order, and the corrected curve (7 min)
- [ ] ✱ Stretch: Plant a fourth fault for your neighbour

#### [day1#wrap-up] Three things to keep

*Day 1 · wrap-up*

- **Shapes and gradients.** Predict the shape first. A gradient has the shape of its weight, and autograd computes what you computed by hand.
- **Five lines and two curves.** Forward, loss, clear, backward, update. Then read the training and validation losses together, against chance.
- **Debug with known answers.** Overfit one batch first. Keep a correct fix even when the curve stays flat, and log every step.

#### [day1#next] Day 2: Vision and transfer

*Next*

The network that reached 0.79 on swatches meets the catalogue photographs. Unfinished labs can be finished at home; each one starts from supplied files.

## Day 2: Vision and transfer

Why convolutions suit images, and how a pretrained model turns 800 labels into a working classifier

#### [day2#title] Vision and transfer

*SDAIA Academy · Deep Learning and Generative AI Fundamentals*

Day 2: Why convolutions suit images, and how a pretrained model turns 800 labels into a working classifier

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-202

#### [day2#agenda] Vision and transfer

*Today*

- **Session 1 · Convolutions and what they detect**: A convolution as one small detector slid over the image, pooling, and what the first layer learns
- **Session 2 · Pretrained backbones**: What a network trained on a large image set already knows, and how to use it as a fixed feature extractor
- **Session 3 · Fine-tuning with little data**: Which layers to unfreeze, at which learning rate, and how augmentation stands in for data you do not have
- **Session 4 · Evaluating a deep model**: Beyond one accuracy number: the confusion matrix, the confident errors and a test set that leaks

#### [day2#review-day1] A flat curve, one more time

*Review · Day 1*

**Question:** A new script trains an eight-class classifier. The loss stays at 2.08 for ten epochs. On 16 examples alone, with the same loss and learning rate, the loss also stays near 2.0 after 300 steps. What do you do next?

- A. Tag the rows and test the data pipeline
- B. Check the loss on a perfect prediction, then sweep the learning rate on the one batch
- C. Collect more labelled examples and train again
- D. Add dropout and weight decay to stabilise the training

### Session 1: Convolutions and what they detect

#### [day2#s1] Convolutions and what they detect

*Session 1*

- Compute a convolution on a small image by hand
- Count the weights of a convolutional and a fully connected layer
- Read first-layer filters and feature maps

Course map: Day 2 of 4, session 1 of 4

#### [day2#photographs] The catalogue photographs are turned, shifted and in colour

*Today's data*

Figure: 8,000 synthetic photographs, 48 by 48 pixels: 6,000 to train, 1,000 to validate, 1,000 to test. Colour says nothing about the class.

#### [day2#mlp-fails] What does yesterday's network reach on the photographs?

*One weight per pixel*

**0.15** validation accuracy of a two-layer network with 885,896 weights on the photographs. Chance is 0.125; on straight swatches it reached 0.79

- A fully connected layer, yesterday's kind, has one weight per pixel and unit: it learns "bright at row 3, column 7"
- Shift a stripe by three pixels and every one of those weights is wrong
- It would need to see each pattern at **every** position and angle

#### [day2#convolution-idea] A convolution slides one small detector over the whole image

*One detector, every position*

- The detector is a kernel (or filter): a small grid of weights, 3 by 3 or 5 by 5
- At each position: multiply kernel and pixels under it, add up
- The result is a feature map: where in the image the kernel's pattern occurs
- The same weights at every position: **a stripe is a stripe wherever it lies**

```python
edge = torch.tensor([[-1., 0., 1.],
                     [-1., 0., 1.],
                     [-1., 0., 1.]])
out[i, j] = (img[i:i+3, j:j+3] * edge).sum()
# 48 x 48 in, 46 x 46 out
```

#### [day2#weights-shared] How many weights does the convolution need?

*Why it is small*

| Item | Value |
| --- | --- |
| Fully connected, 6,912 inputs to 128 units | 884,864 |
| Convolution, 16 kernels of 5 by 5 by 3 | 1,216 |

- Sharing weights across positions cuts the first layer **700 times**
- Whole network: three convolution layers and a last linear layer, **25,096 weights**
- Fewer weights to fit, and each one sees every position of every image

#### [day2#pooling-and-depth] Pooling shrinks the map; depth widens what a unit sees

*The rest of the network*

1. **Conv 5×5, 16** edges and bars, 48 × 48
2. **Pool, conv 3×3, 32** corners and crossings, 24 × 24
3. **Pool, conv 3×3, 64** motifs, 12 × 12
4. **Average, linear** 64 numbers, then 8 scores

- Max pooling keeps the largest value of each 2 by 2 square: half the size, less sensitive to a small shift
- After two poolings, one unit of the third layer sees a 20-pixel patch
- The final **average over all positions** asks "does this motif occur?", not "where?"

#### [day2#cnn-result] 35 times fewer weights: what does it reach?

*Convolution, measured*

| Network, 6,000 training photographs | Weights | Validation accuracy |
| --- | --- | --- |
| Two layers, fully connected, 5 epochs | 885,896 | 0.15 |
| Convolutional, saved weights (8 epochs) | 25,096 | 0.71 |
| Convolutional, 2 more epochs in the lab | 25,096 | 0.86 |

#### [day2#first-layer-filters] Nobody designed these filters; they are what lowered the loss

*What the first layer learnt*

Figure: The 16 first-layer filters of the saved network, each rescaled to its own range.

- Bars and edges at different angles
- Colour contrasts: one yarn against another
- Deeper layers combine them; those are too abstract to draw as pictures

#### [day2#check-conv] What does the convolution buy?

*Checkpoint*

**Question:** The master weaver photographs the same striped rug twice; in the second photograph the rug sits four pixels to the right. Which statement about the first layer of each network is right?

- A. Both layers give the same output for the two photographs
- B. The convolution gives the same feature map for the two photographs
- C. The convolution needs both photographs in training to recognise the second
- D. The convolution's feature map shifts by four pixels; its values stay the same

#### [day2#lab-2-1] A small convolutional network

Lab 2.1 · 25 min

Train a small convolutional network on the catalogue photographs from a supplied checkpoint and visualise its first-layer filters.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D2_1_small_cnn.ipynb)

- [ ] A convolution by hand (5 min)
- [ ] Build the network and count its weights (6 min)
- [ ] Train from the supplied checkpoint (8 min)
- [ ] First-layer filters and feature maps (6 min)
- [ ] ✱ Stretch: Shift every test image by four pixels and compare the two networks; then count the last layer with the map flattened instead of averaged

### Session 2: Pretrained backbones

#### [day2#s2] Pretrained backbones

*Session 2*

- Remove the head of a pretrained network and extract features
- Prepare images the way the backbone was trained
- Train a linear classifier on frozen features

Course map: Day 2 of 4, session 2 of 4

#### [day2#eight-hundred-labels] The cooperative has 800 labelled photographs, not 6,000

*The real constraint*

- Labels cost an expert's time: the master weaver named 100 photographs per pattern
- This morning's network, trained from scratch (from random weights) on those 800

**0.48** test accuracy, small network from scratch on 800 photographs (supplied run, 60 seconds)

> **This is the baseline of the day.** Every result this afternoon is read against it, on the same 1,000 test photographs.

#### [day2#pretrained-backbone] Someone has already trained the filters on a million photographs

*Someone else's training*

- A backbone is a pretrained network: trained beforehand on a large, general image set, published as a file of weights
- Early layers: edges, colours. Middle: textures, repeated shapes. Last layer: that set's own classes
- Reusing the early and middle layers for a new task is transfer learning: every image task needs them

- **In the lab: ResNet-18.** 11.7 million weights, 11.2 million without its 1,000-class last layer, trained on ImageNet-1k (1.28 million photographs, 1,000 everyday classes). A 45 MB download, loaded with one line (torchvision; the same weights are in timm).

#### [day2#remove-head] Remove the last layer and the network returns 512 features

*Feature extraction*

```python
m = torchvision.models.resnet18(
        weights="IMAGENET1K_V1")
m.fc = nn.Identity()   # was 512 -> 1000
m.eval()
with torch.no_grad():
    features = m(prepare(X))   # (N, 512)
```

- The last, 1,000-class layer, the head, is the only part about ImageNet's classes
- Everything before it becomes a fixed function: photograph in, 512 numbers out
- Frozen: no gradients, nothing trained; the backbone also runs in evaluation mode

#### [day2#prepare-as-trained] Feed a backbone what it was trained on

*Preprocessing*

- **Standardise** each colour channel with the mean and standard deviation of the backbone's training set
- **Resize** towards the size it was trained at: its filters expect motifs of a certain size in pixels
- These numbers belong to the weights; they are published with them

> **What goes wrong.** Raw pixels in [0, 1] fed to a backbone raise no error. The features are just worse, by a little or by a lot: yesterday's quiet kind of fault.

#### [day2#linear-probe] One linear layer on frozen features is the cheapest transfer

*The classifier*

- Extract features once; they are a table of numbers now
- Standardise with statistics of the **training** features
- Train `Linear(512, 8)`: 4,104 weights, seconds

| Item | Value |
| --- | --- |
| From scratch, 800 photographs | 0.48 |
| Frozen features + linear layer | 0.77 |

#### [day2#where-features-come-from] A backbone carries the terms of the data it was trained on

*Two layers of terms*

- **The code and the weights file.** torchvision is under a BSD 3-clause licence, and the model card (the page published with the weights) states the same licence.
- **The training data.** ImageNet's terms of access allow non-commercial research and educational use. Whether weights trained on it may be used in a shop is a question for the licensing and data protection officer, not for the engineer alone.

> **The habit for the capstone.** For every model and dataset: its licence, its provenance (where it came from), and who checked. Day 4 makes this a column of the model-choice table.

#### [day2#check-frozen] Which statistics?

*Checkpoint*

**Question:** The junior engineer extracts features for 800 training and 1,000 test photographs. Before the linear layer he standardises them. Which mean and standard deviation does he use for the test features?

- A. Those of the 800 training features
- B. Those of the 1,000 test features
- C. The ImageNet mean and standard deviation of the backbone
- D. Those of all 1,800 features together

#### [day2#lab-2-2] Frozen features

Lab 2.2 · 25 min

Extract features from the 800 labelled images with a pretrained image model and train a linear classifier on them.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D2_2_frozen_features.ipynb)

- [ ] Load the backbone and remove its head (4 min)
- [ ] Resize and normalise as the backbone expects (4 min)
- [ ] Extract features without gradients (7 min)
- [ ] A linear classifier on the features (6 min)
- [ ] Against training from scratch on the same 800 (4 min)
- [ ] ✱ Stretch: Take the features one block earlier and compare

### Session 3: Fine-tuning with little data

#### [day2#s3] Fine-tuning with little data

*Session 3*

- Freeze and unfreeze chosen blocks of a network
- Apply augmentation that keeps the label true
- Compare frozen features, partial fine-tuning and training from scratch on one test set

Course map: Day 2 of 4, session 3 of 4

#### [day2#three-options] Three ways to use 800 labels, from least to most trained

*The choice*

- **Frozen features.** Train only a new head. Seconds. Cannot damage the backbone, cannot adapt it either.
- **Partial fine-tuning.** Fine-tuning trains pretrained weights further. Here: the head and the last block (group of layers) or two.
- **Full fine-tuning.** Train everything at a small rate. The most capacity to adapt, and to overfit little data.

> **Rule of thumb.** The less data you have and the closer your images are to the backbone's, the more you freeze. Then measure.

#### [day2#freezing-in-code] A frozen weight has no gradient and is never updated

*Freezing*

```python
m.fc = nn.Linear(512, 8)
for p in m.parameters():
    p.requires_grad = False
for p in m.layer4.parameters():
    p.requires_grad = True
for p in m.fc.parameters():
    p.requires_grad = True
```

**75%** of ResNet-18's weights, without the head, sit in its last block: 8.4 of 11.2 million

"Only the last block" is still 8 million numbers fitted to 800 photographs.

#### [day2#two-learning-rates] Small steps for what is already good, larger steps for what is new

*Learning rates*

```python
optimiser = torch.optim.Adam([
    {"params": m.layer4.parameters(),
     "lr": 3e-4},
    {"params": m.fc.parameters(),
     "lr": 3e-3},
])
```

- The pretrained block starts from useful weights: it is nudged
- The new head starts from random numbers: it must travel
- One large rate for both destroys the block in the first steps

#### [day2#augmentation] Augmentation is extra data that costs no labels, if it keeps the label true

*Changed copies*

- **Safe for these patterns.** Flips, small shifts, a rotation, a change of colours: a flipped chevron is a chevron, and the class does not depend on colour.
- **Not safe everywhere.** Flip a photograph of text or of a left-hand glove and the label is wrong. A heavy blur can turn a wave into a stripe.

- Applied to each batch in **training** only, with new random choices every time
- The validation and test photographs are never augmented

#### [day2#results-table] What did transfer buy, and what did fine-tuning add?

*Transfer, measured*

| 800 labelled photographs, same 1,000 test photographs | Test accuracy | Weights trained | Seconds |
| --- | --- | --- | --- |
| Small network from scratch | 0.476 | 25,096 | 60 |
| Frozen features + linear layer | 0.774 | 4,104 | 24 |
| Last block fine-tuned, with augmentation | 0.788 | 8,397,832 | 102 |

> **Transfer bought 30 points; fine-tuning, 1.4 more**, for four times the time and 2,000 times the trained weights. On 1,000 test photographs, 1.4 points is 14 photographs.

#### [day2#when-finetuning-pays] Fine-tuning pays more when the new images differ more

*Beyond this table*

- Close to the backbone's data, little data: **frozen features** are hard to beat
- Far from it (medical scans, satellite images, microscope slides), more data: **unfreeze more**
- Always keep the frozen-feature result as the row to beat: it costs seconds
- A time budget is part of the task: here, a laptop processor's

Further: models that read images and text together, AE-408; small models on devices, AE-206.

#### [day2#check-finetune] What went wrong in the first epoch?

*Checkpoint*

**Question:** The junior engineer unfreezes the last block of a pretrained backbone and trains it with a new head, one Adam optimiser at a learning rate of 0.01 for everything. After one epoch, validation accuracy is below what frozen features gave. What is the most likely cause?

- A. The augmentation made the training images too different
- B. Too few of the backbone's layers were left frozen
- C. The large steps overwrote the pretrained weights of the block
- D. The new head had too few weights to use the features

#### [day2#lab-2-3] Fine-tune the last block

Lab 2.3 · 25 min

Fine-tune the last block with augmentation on 800 images and compare with the supplied frozen-feature and from-scratch results.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D2_3_fine_tune.ipynb)

- [ ] Freeze all but the last block and the head (5 min)
- [ ] Augmentation that keeps the label true (5 min)
- [ ] Fine-tune with two learning rates (9 min)
- [ ] The results table on one test set (6 min)
- [ ] ✱ Stretch: Unfreeze one more block and measure the cost in time

### Session 4: Evaluating a deep model

#### [day2#s4] Evaluating a deep model

*Session 4*

- Read a confusion matrix by class
- Inspect the most confident errors and sort them by cause
- Find near-duplicates between training and test images and report accuracy without them

Course map: Day 2 of 4, session 4 of 4

#### [day2#one-number-hides] "0.79" answers none of the director's next three questions

*Evaluation*

- **Which patterns?** Is it 0.79 on every class, or perfect on six and guessing on two? The confusion matrix: true labels against predictions.
- **What kind of errors?** Hard photographs, a systematic confusion, or labels that are wrong? The confident errors.
- **Can I trust the test?** Has the model seen some test photographs before? The duplicate check.

#### [day2#confusion-matrix] Two pairs of classes hold most of the errors

*Reading the matrix*

> **Recap.** Recall: the share of the relevant items found. Precision: the share of found items that are relevant.

| Labelled as | Photographs | Recall | Most often mistaken for |
| --- | --- | --- | --- |
| chevron | 127 | 0.50 | wave (62 times) |
| dot | 143 | 0.69 | diamond (30 times) |
| diamond | 138 | 0.78 | dot (18 times) |
| wave | 123 | 0.86 | chevron (15 times) |
| check | 118 | 0.97 | star (2 times) |

> **Read the direction.** Chevrons are called waves four times as often as waves are called chevrons: at 48 pixels a zigzag's corners blur into curves, and the model's default between the two is "wave".

#### [day2#confident-errors] What do the model's most confident errors show?

*Confident errors*

Figure: The ten test photographs on which the model was most confidently wrong, each with its label and the model's prediction. In several the picture plainly shows the pattern the model named, not the one on the label.

- Sort the wrong predictions by the model's confidence
- Look at the top ten, one by one
- Either the model learnt something wrong, or **the label is wrong**
- Five of the ten were wrong labels; of the 12 in the test set, the model disagreed with 11

#### [day2#near-duplicates] The same photograph in training and in test is not a test

*Twins across the split*

Figure: Top: test. Bottom: its nearest training photograph. Four re-uploads, then two honest look-alikes.

- Makers upload a photograph twice; a random split puts one copy on each side: a near-duplicate pair
- Fingerprint every image, compare test against training
- Sorted similarities: 0.999, 0.998, 0.997, then a drop to 0.972
- **40** test photographs above 0.985

#### [day2#report-without] Report the accuracy without the photographs the model had seen

*What to report*

- **0.788** all 1,000 test photographs
- **1.000** the 40 near-duplicates
- **0.779** the other 960: the number to report

> **Here it moved the number by one point.** In a set where a quarter of the test images have a twin in training, the same check changes the decision. You do not know which case you are in until you look.

#### [day2#evaluation-habits] What stands behind a number in your capstone README

*The habits*

1. The test set, its size, and how it was kept apart
2. The result of a **simpler alternative** on the same test set
3. The confusion matrix, and the two worst pairs in words
4. The confident errors you looked at, and what they were
5. The duplicate check, and the number without duplicates

#### [day2#check-evaluation] What do you do with this error?

*Checkpoint*

**Question:** On a test photograph labelled "diamond" the model says "check" with a confidence of 0.999. You look at the photograph: it shows a checked cloth. What is the right next step?

- A. Add the photograph to the training set with its label and fine-tune again
- B. Send it to the owner of the labels and count such cases
- C. Delete the photograph from the test set and report the new accuracy
- D. Add a confidence cut-off so that the model abstains here

#### [day2#lab-2-4] Errors and near-duplicates

Lab 2.4 · 25 min

Build a confusion matrix for the fine-tuned model, inspect its ten most confident errors and check the splits for near-duplicates.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D2_4_errors_duplicates.ipynb)

- [ ] The confusion matrix (6 min)
- [ ] The ten most confident errors (7 min)
- [ ] Near-duplicates between training and test (8 min)
- [ ] Accuracy with and without them (4 min)
- [ ] ✱ Stretch: Precision and recall per class

#### [day2#wrap-up] Three things to keep

*Day 2 · wrap-up*

- **Convolution shares weights.** One small detector at every position: 25 thousand weights learnt what 886 thousand could not.
- **Start from someone's weights.** With 800 labels: 0.48 from scratch, 0.77 on frozen features, 0.79 fine-tuned. Keep the cheap row as the one to beat.
- **Look behind the number.** Confusion pairs, confident errors, duplicates. Then report the number you can defend.

#### [day2#next] Day 3: Transformers and embeddings

*Next*

From pixels to text: how a model reads words, and a search over the cooperative's bilingual catalogue. Unfinished labs can be finished at home.

## Day 3: Transformers and embeddings

How text becomes tokens and vectors, what attention computes, and where bilingual search fails

#### [day3#title] Transformers and embeddings

*SDAIA Academy · Deep Learning and Generative AI Fundamentals*

Day 3: How text becomes tokens and vectors, what attention computes, and where bilingual search fails

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-202

#### [day3#agenda] Transformers and embeddings

*Today*

- **Session 1 · Tokens, including Arabic**: How a tokeniser cuts text, why Arabic costs more tokens, how normalisation folds spelling variants, and what the count changes downstream
- **Session 2 · Attention step by step**: Scaled dot-product attention as four lines of tensor code, with the mask that makes a decoder
- **Session 3 · Sentence embeddings**: One vector per text, cosine similarity, brute-force search and recall at k
- **Session 4 · Multilingual search and its failures**: What a multilingual embedding model does with Arabic, English and mixed queries, and how to read its failures

#### [day3#review-day2] Which row would you keep?

*Review · Day 2*

**Question:** Frozen features reach 0.774 in 24 seconds; fine-tuning the last block reaches 0.788 in 102 seconds, on the same 1,000 test photographs. Which one goes on the upload page?

- A. The fine-tuned model, because its accuracy is higher
- B. The frozen-feature model, because it trains four times faster
- C. Either: the test cannot tell them apart, so decide on cost and simplicity, or test more
- D. Neither: with 800 labels a model should be trained from scratch

#### [day3#transformer-map] Text in, one piece of text out: five stations

*The map for two days*

1. **1 · Cut** text cut into numbered pieces
2. **2 · Vectors** a vector per piece, plus its position
3. **3 · Mixing** pieces gather from each other
4. **4 · Scores** one per piece of the vocabulary
5. **5 · Choice** one piece is chosen

All of it must fit in a fixed number of pieces. Today: stations 1 to 3. Tomorrow: 4 and 5.

### Session 1: Tokens, including Arabic

#### [day3#s1] Tokens, including Arabic

*Session 1*

- Tokenise a sentence and read its pieces
- Compare token counts of Arabic and English text across tokenisers
- Normalise Arabic spelling variants and say what a rule merges
- Price what the token count changes: the window, the time and the cost

Course map: Day 3 of 4, session 1 of 4

#### [day3#model-reads-tokens] A model never sees text, only numbered pieces of it

*Station 1*

"A red striped rug" for Qwen2.5: 4 pieces

`A` ` red` ` striped` ` rug`

The same in Arabic, سجادة مخططة حمراء: 9 pieces

`س` `ج` `ادة` ` م` `خط` `طة` ` ح` `مر` `اء`

- A tokeniser cuts text into tokens: pieces from a fixed vocabulary
- Frequent words are one token; rare words are several
- The tokeniser **belongs to the model**

#### [day3#subword-vocabulary] Subword vocabularies are learnt from text by merging frequent pairs

*How the vocabulary is built*

- Start from single bytes; merge the most frequent pair; repeat
- What was frequent in the **training text** becomes one token
- Anything can still be written, byte by byte

| Tokeniser in the lab | Vocabulary | Built from |
| --- | --- | --- |
| GPT-2 | 50,257 | English web text |
| Qwen2.5 | 151,665 | Multilingual text |
| multilingual-e5 | 250,002 | About 100 languages |

#### [day3#arabic-costs-more] Does a multilingual tokeniser close the gap for Arabic?

*Arabic, counted*

| Twelve products, each described in both languages | Tokens per English word | Tokens per Arabic word | Arabic tokens ÷ English tokens |
| --- | --- | --- | --- |
| GPT-2 (built from English) | 1.54 | 4.71 | 3.14 |
| Qwen2.5 (multilingual) | 1.86 | 2.51 | 1.39 |
| multilingual-e5 | 1.68 | 1.94 | 1.18 |

> **No tokeniser closes it. Two causes.** Few Arabic pieces: bytes, two per letter. And an Arabic word carries more: باللون is "in the colour".

#### [day3#how-customers-write] Customers do not write like the catalogue

*Beyond the catalogue*

| The same rug | Text | GPT-2 | e5 | Qwen2.5 |
| --- | --- | --- | --- | --- |
| Catalogue Arabic | سجادة مخططة حمراء | 20 | 7 | 9 |
| With short vowels | سَجَّادَة مُخَطَّطَة حَمْرَاء | 35 | 23 | 25 |
| Gulf dialect | زولية حمرا مقلمة | 17 | 7 | 8 |
| Arabizi (Latin letters) | sajjada mukhattata 7amra | 11 | 8 | 12 |
| English | red striped rug | 3 | 4 | 3 |

> **What goes wrong.** Each short-vowel mark is a character: vowelled text costs two to three times the tokens. The dialect row uses other words, not other spellings.

#### [day3#normalise-arabic] Fold the spellings that vary, the same way for the catalogue and the query

*Folding spellings*

| Rule | Example |
| --- | --- |
| Alef with hamza or madda to bare alef | أ إ آ → ا |
| Ta marbuta to ha; alef maqsura to ya | ة → ه · ى → ي |
| Remove tatweel and short-vowel marks | ســجَّادَة → سجاده |
| Arabic-Indic digits to 0 to 9 | ١٢٠ → 120 |

- This is normalisation: three spellings become **one string**, so search matches them
- Qwen tokens: vowelled rug 25 → 9; size 15 → 9
- Dialect and Arabizi do not move: folding is not translating

> **Every rule loses something.** مدرسة (a school) and مدرسه (his teacher) become one word.

#### [day3#three-bills] Three bills are paid in tokens

*Why you count*

- **The window.** The context window is the most tokens a model reads at once: 2,048 hold about 86 English descriptions, 62 Arabic.
- **The time.** A generating model writes one token per step: more tokens, more waiting.
- **The price.** The whole catalogue: about 47,000 tokens in English, 65,000 in Arabic. 39% more on any per-token price.

#### [day3#embedding-and-position] Each token number becomes a vector, and gets its position added

*Station 2*

- The vector is the token's embedding: one learnt row of a table, hundreds of numbers long
- A **position** signal is added: without it, the next station treats text as a bag of tokens

- **In numbers.** Qwen2.5-0.5B: 151,936 rows of 896 numbers, 136 million of its 494 million weights.

#### [day3#check-tokens] Why did the Arabic prompt not fit?

*Checkpoint*

**Question:** The shop manager pastes 70 product descriptions into a small model with a window of 2,048 tokens. The English batch is answered; the Arabic batch of the same 70 products loses its beginning. What explains it?

- A. The Arabic descriptions have more characters than the English ones
- B. The Arabic descriptions need more tokens for the same content
- C. The tokeniser has no Arabic pieces and skips unknown words
- D. The model's window is smaller for right-to-left languages

#### [day3#lab-3-1] Three tokenisers

Lab 3.1 · 25 min

Tokenise the same Arabic and English product sentences with three tokenisers, compare the token counts, write an Arabic normaliser and price the difference.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D3_1_three_tokenisers.ipynb)

- [ ] One sentence pair, three tokenisers (4 min)
- [ ] Token counts for twelve pairs (5 min)
- [ ] Tokens per word, Arabic against English (4 min)
- [ ] Variants, dialect and a normaliser (7 min)
- [ ] What the count changes: the window and the price (5 min)
- [ ] ✱ Stretch: Normalise the twelve Arabic descriptions and find the rule that saves the most tokens

### Session 2: Attention step by step

#### [day3#s2] Attention step by step

*Session 2*

- Compute attention scores, weights and outputs for a toy sequence
- Apply a causal mask and say what it prevents
- Check an implementation against the library function

Course map: Day 3 of 4, session 2 of 4

#### [day3#why-attention] A word means what its neighbours make it mean

*Station 3*

- "red striped wool **rug**": the vector of "rug" should learn its colour, pattern and material
- A convolution looks at fixed neighbours; text needs **any** position

- **One sentence.** Attention replaces each token's vector by a weighted mean of all tokens' vectors, with weights computed from the tokens.

#### [day3#query-key-value] Every token asks a question, offers a label and carries a content

*Three views of one token*

- **Query.** What this token is looking for. `Q = X @ Wq`
- **Key.** What this token can be found by. `K = X @ Wk`
- **Value.** What this token hands over when it is found. `V = X @ Wv`

- Three learnt matrices; the rest of attention has **no weights**
- Score of token i for token j: query i · key j

#### [day3#four-lines] Scaled dot-product attention is four lines

*The mechanism*

```python
S = Q @ K.T / math.sqrt(d)          # 1 scores: every query against every key
S = S.masked_fill(future, -inf)     # 2 hide later tokens (next slide)
A = torch.softmax(S, dim=-1)        # 3 weights: each row adds up to 1
out = A @ V                         # 4 a weighted mean of the values
```

> **Shapes.** Five tokens of 8 numbers: Q, K, V are (5, 8); scores (5, 5); output (5, 8) again.

#### [day3#causal-mask] A decoder, a model that writes text, may look back, never ahead

*The mask*

|  | red | striped | wool | rug | . |
| --- | --- | --- | --- | --- | --- |
| red | 1.00 | 0 | 0 | 0 | 0 |
| striped | 0.31 | 0.69 | 0 | 0 | 0 |
| wool | 0.15 | 0.09 | 0.75 | 0 | 0 |
| rug | 0.18 | 0.19 | 0.15 | 0.48 | 0 |
| . | 0.18 | 0.16 | 0.38 | 0.05 | 0.22 |

- Rows look; columns are looked at
- The causal mask sets scores above the diagonal to minus infinity: weight exactly 0
- In training, the next token is the **answer**: it must not be visible

#### [day3#block-and-stack] A transformer repeats one block many times

*From one layer to a model*

1. **Attention** several heads side by side: tokens exchange information
2. **Feed-forward** a small two-layer network on each token by itself
3. **Repeat** 24 blocks in Qwen2.5-0.5B

- **Heads**: parts of the vector attend separately, so a token can look for several things
- Skip connections (each block adds its input to its output) and rescaling layers: depth that still trains
- Attention's cost grows with the **square** of the number of tokens

#### [day3#three-architectures] The mask decides what a transformer is for

*Three shapes*

- **Encoder.** An encoder has no mask: every token sees the whole text. For classifying and **embedding**. This afternoon.
- **Decoder.** Causal mask: each token sees the past. For **generating**. Tomorrow, and every chat assistant.
- **Encoder-decoder.** An encoder reads; a decoder writes while attending to it. For translation.

#### [day3#check-attention] What does the mask protect?

*Checkpoint*

**Question:** The junior engineer trains a small decoder to predict the next token of product descriptions and forgets the causal mask. The training loss falls to almost zero within one epoch. When he asks the model to write a description, it produces nonsense. Why?

- A. It memorised the training descriptions and cannot generalise
- B. It never learnt the order of the tokens in a sentence
- C. Its learning rate was too high for a model of that size
- D. In training each position could read the token it had to predict

#### [day3#lab-3-2] Attention by hand

Lab 3.2 · 25 min

Implement scaled dot-product attention for a toy sequence and check it against the library function.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D3_2_attention.ipynb)

- [ ] Scores: queries against keys (6 min)
- [ ] Weights: a softmax per row (4 min)
- [ ] The causal mask (6 min)
- [ ] The output, checked against the library (5 min)
- [ ] Read an attention pattern (4 min)
- [ ] ✱ Stretch: Split the vectors into two heads

### Session 3: Sentence embeddings

#### [day3#s3] Sentence embeddings

*Session 3*

- Embed texts and compare them with cosine similarity
- Build a brute-force search over 4,000 vectors
- Measure recall at 5 on labelled queries against a keyword baseline

Course map: Day 3 of 4, session 3 of 4

#### [day3#one-vector-per-text] An embedding model turns a whole text into one vector, its sentence embedding

*One vector per text*

1. **Text** a description or a query
2. **Encoder** one vector per token
3. **Pool** the mean over the tokens
4. **One vector** 384 numbers, scaled to length 1

- Trained on pairs that belong together (a question and its answer): **pulled together, others pushed apart**
- Similar meanings lie close; you search by distance

#### [day3#cosine-similarity] Cosine similarity compares directions, not lengths

*Similarity*

- `cos(a, b) = a · b / (|a| |b|)`: 1 for the same direction, 0 for a right angle
- For vectors of length 1 it is the **dot product**: one matrix product scores every description

```python
D = U.embed(texts, "passage: ")  # (4000, 384)
q = U.embed([query])[0]          # (384,)
sims = D @ q                     # (4000,)
top = np.argsort(-sims)[:5]
```

#### [day3#similarities-are-a-ranking] One query against four kinds of text

*Similarity, measured*

| Compared with "a red striped rug" | Cosine similarity |
| --- | --- |
| Its Arabic translation, سجادة مخططة باللون الأحمر | 0.87 |
| An English paraphrase, "a crimson carpet with lines" | 0.83 |
| Another product, "a blue dotted shawl" | 0.79 |
| An unrelated question, "how do I return an order?" | 0.78 |

> **Read them as a ranking, not a scale.** A cut-off such as "similar above 0.7" copied from another model fails: here everything is above 0.7; the whole ranking happens between 0.76 and 0.90.

#### [day3#brute-force-and-indexes] Brute force is exact and enough for thousands; an index trades exactness for speed

*Searching*

- **Brute force.** Compare the query with every vector. Exact; 4,000 take under a millisecond.
- **An approximate index.** A query visits only some vectors (FAISS is one example). Needed from millions; it may miss a neighbour.

> **Start exact.** Measure quality with brute force first. Then an index has something to be compared with.

#### [day3#recall-at-k] Of what should come back, how much is in the first five?

*The measure*

- The shop's team wrote 50 queries and marked the **relevant** descriptions
- Usually two products per query, each in two languages: **four** relevant descriptions
- Recall at 5 = relevant in the first five ÷ all relevant, averaged over queries

- query: red wavy table runner
- 1 ✓: This table runner is wavy and red. Material: camel hair.
- 2 ✓: Wavy table runner made of linen. Colour: red.
- 3: Wavy table runner made of palm fibre. Colour: orange.
- 4: Wool table runner with a wavy design in white.

#### [day3#recall-result] Embeddings against keywords, on 50 labelled queries

*Search, measured*

| Recall at 5 | All 50 | English (20) | Arabic (20) | Mixed (10) |
| --- | --- | --- | --- | --- |
| Keywords (the simpler alternative) | 0.175 | 0.263 | 0.113 | 0.125 |
| Embeddings | 0.225 | 0.300 | 0.188 | 0.150 |

- Embeddings better on 15 queries, keywords on 4, equal on 31
- 21 of 50 queries find nothing relevant in the first five: better than keywords, and not good

#### [day3#check-recall] What does this recall mean?

*Checkpoint*

**Question:** A query has four relevant descriptions. The search returns five results; two of them are relevant. A colleague says: "two out of five, so recall at 5 is 0.4". What is the right figure?

- A. 0.5: two of the four relevant descriptions were found
- B. 0.4: two of the five results are relevant
- C. 1.0: at least one relevant description is in the first five
- D. 0.8: four relevant descriptions for five places

#### [day3#lab-3-3] Catalogue search

Lab 3.3 · 25 min

Embed the product descriptions, build a brute-force search and measure recall at 5 on the 50 labelled queries.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D3_3_catalogue_search.ipynb)

- [ ] Embed and compare six sentences (5 min)
- [ ] Brute-force search over the catalogue (7 min)
- [ ] Recall at 5 on 50 queries (8 min)
- [ ] Against a keyword baseline (5 min)
- [ ] ✱ Stretch: Time the search and estimate it for a million descriptions

### Session 4: Multilingual search and its failures

#### [day3#s4] Multilingual search and its failures

*Session 4*

- Compare recall by query language
- Separate a failure of language from a failure of wording
- Write up three failure cases with a likely cause and a fix to try

Course map: Day 3 of 4, session 4 of 4

#### [day3#split-the-number] A low number is a question: split it until it answers

*Failure analysis*

1. **1 · Split** by query language, by how the query is worded
2. **2 · Look** at what came back for the failed queries
3. **3 · Name** a likely cause for each kind of failure
4. **4 · Try** one small fix per cause, and measure it

> **Mind the group sizes.** 20, 20 and 10 queries: one query is 5 or 10 points of its group.

#### [day3#language-wall] Does the search cross from one language to the other?

*Split by language*

- **100%** of the top-5 results are in the query's own language
- **0.47** of the same-language relevant descriptions were found
- **0.00** of the other-language relevant descriptions were found

- The best other-language match sits at a median rank of **1,988 of 4,000**
- Half the relevant descriptions are behind a wall: recall at 5 cannot pass 0.5

#### [day3#two-fixes] Which fix gets past the wall?

*Two fixes, both measured*

| Recall at 5 | All 50 | English | Arabic | Mixed |
| --- | --- | --- | --- | --- |
| Plain search | 0.225 | 0.300 | 0.188 | 0.150 |
| A: three results from the query's language, two from the other | 0.210 | 0.300 | 0.150 | 0.150 |
| B: after each result, add the same product's other description | 0.335 | 0.475 | 0.250 | 0.225 |

> **Fix A asked the model to cross the wall and it could not.** Fix B used a fact the catalogue already had: which two descriptions are one product.

#### [day3#how-queries-fail] The remaining failures: customers write unlike the catalogue

*Reading the failures*

| Query | What came back | Likely cause |
| --- | --- | --- |
| I am looking for a indigo pillow cover with a zigzag design | Cushion covers with dots and triangles, other colours | Synonyms: the catalogue says "chevron" and "blue" |
| ودي بجزدان بنقاط أخضر زينة | Green wall hangings, belts and blankets | A dialect word for the product; only the colour matched |
| abgha salla mu3ayyanat aswad | Shawls in other patterns and colours | Arabizi: Arabic in Latin letters and digits |
| أبحث عن فاصل كتاب بنقشة النجوم لونها أحمر | Star-patterned bookmarks in orange and black | Wrong attribute: right product and pattern, another colour |

#### [day3#multilingual-is-uneven] "Multilingual" is a claim to test on your own languages and your own text

*Multilingual models*

- Quality follows how much text of a language was in training
- Standard Arabic is covered far better than **dialects**; **Arabizi** and **mixed-language queries** are rarer still
- Spellings vary: normalise the catalogue and the query alike, then measure
- Report results **per language**; an average hides the group served worst

> **Responsible use.** A service that works worse in one language treats its users unequally.

#### [day3#what-to-write-down] A failure case has four parts

*The write-up*

1. **The query**, as the customer wrote it
2. **What came back**, in your words
3. **A likely cause**: say "likely", you have not proven it
4. **One fix to try**, small enough to measure

- **Why "likely".** One query proves no cause. The fix is the experiment: if recall rises on that kind of query, the cause was right.

#### [day3#check-wall] What do you tell the shop manager?

*Checkpoint*

**Question:** The shop manager reads "recall at 5: English 0.48, Arabic 0.25" after fix B and proposes to translate every Arabic query to English first. Which reply uses what the lab measured?

- A. "No need: the gap may be chance, so Arabic search is fine as it is"
- B. "Better to replace the model by a larger one before anything else"
- C. "Worth a test: the Arabic failures were mostly dialect and synonyms, which translation may not fix"
- D. "It will work: the wall between the languages was the whole problem"

#### [day3#lab-3-4] Failures by language

Lab 3.4 · 25 min

Compare Arabic, English and mixed queries, find where the relevant descriptions rank and collect three failure cases with a likely cause.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-202/blob/main/labs/D3_4_failures_by_language.ipynb)

- [ ] Recall at 5 by query language (5 min)
- [ ] Same-language and cross-language hits (6 min)
- [ ] Two fixes: merge by language, pair by product (6 min)
- [ ] Three failure cases with a likely cause (8 min)
- [ ] ✱ Stretch: Fold Arabic spelling variants and measure again

#### [day3#wrap-up] Three things to keep

*Day 3 · wrap-up*

- **Count and normalise.** Window, time and price are paid in tokens; Arabic costs 1.2 to 3 times as much. Fold spellings at both ends.
- **Attention is four lines.** Scores, mask, softmax, weighted mean. The mask makes a decoder; the position signal gives it order.
- **Measure search per language.** 0.23 overall hid a wall between two languages. A baseline, a split and three failure cases found it.

#### [day3#next] Day 4: Generation and model choice

*Next*

Stations 4 and 5: scores over the vocabulary, and how one token is chosen. Then further training, other heads, and a model choice from this week's measurements.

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

## Capstone: Capstone: a small model for the cooperative, defended live

An image classifier, a bilingual search or a constrained text generator, with its curves, its comparison, its latency and its licences

#### [capstone#title] Capstone: a small model for the cooperative, defended live

*SDAIA Academy · Deep Learning and Generative AI Fundamentals*

Capstone: An image classifier, a bilingual search or a constrained text generator, with its curves, its comparison, its latency and its licences

AI Engineering Track · 4 teaching days + capstone day · 8 min talk and demo · 4 min Q&A · AE-202

#### [capstone#agenda] Check, build, publish, defend

*Capstone day*

- **The supervised exit check**: one hour, on paper, without AI assistance
- **Build and measure**: your model, the simpler alternative, the same test for both
- **Publish**: the public repository, with logs and a README from the template
- **Defend**: eight minutes each, then four minutes of questions with one live change

#### [capstone#exit-check] The supervised check: four things you can do with a pen

*20% of the result*

- **Shapes and gradients by hand**: a small network, one step of the chain rule
- **Reading a learning curve**: what the curve says, and what you would change
- **The transformer diagram**: five blanks and two generated outputs to explain
- **Sampling settings**: what temperature and the nucleus do to an output

- **Conditions.** Proctored, on paper, no AI assistance, no notes. To pass the course: at least 60% on this check, at least 60% on the capstone rubric, and 70% overall.

#### [capstone#the-brief] One small model for one use case of the cooperative

*What you build*

| Task | You build | The simpler alternative | Measured on |
| --- | --- | --- | --- |
| **Pattern classifier** | Eight patterns, from the 800 labelled photographs | The small network trained from scratch | The 1,000 test photographs, near-duplicates removed |
| **Catalogue search** | A search over the 4,000 descriptions | Keyword search | Recall at 5 per language: the 50 queries and 20 of your own |
| **Description drafter** | One product line of at most 20 words from a small open-weight model | A sentence template | Rule violations and variation on 20 products, and 20 drafts you read yourself |

> **Alone, with any assistant.** AI assistance is fully allowed. The commit history, the logs and the defence show that the work is yours.

#### [capstone#readme-reports] Five things, each with a number and how it was measured

*What the README reports*

- **Training curves or runs.** At least two measured runs, and what you read from each.
- **Test results.** Per class or per language, on a test you can call fair, with three failures and a likely cause each.
- **The simpler alternative.** The same test for both. The difference in items as well as in points.

- **Latency and size.** Median time of one request on a laptop processor, and the size of the model file.
- **Licences and limits.** The licence and provenance of every model and dataset, with its address, and the limits written for the person who reads the output.

#### [capstone#rubric] Five criteria, 100 points

*How the repository is scored*

| Item | Value |
| --- | --- |
| Working model and training | 25 points |
| Evaluation against a simpler alternative | 25 points |
| Measurement of latency and size | 15 points |
| Licence and limits | 15 points |
| Reproducibility | 20 points |

> **The result.** The repository is 60%, the live defence 20%, the supervised check 20%.

#### [capstone#format] 8 minutes to present, 4 to answer, one change made live

*The defence*

- **1 · The task and the model.** Which use case, what you built, one decision you rejected.
- **2 · What you measured.** Against the simpler alternative, on the same test. Latency, size, licences.
- **3 · Where it fails.** Three failures with a likely cause, and the limits you wrote.

> **In the questions.** The assessor picks one curve or one failure for you to explain, and names one hyperparameter. Say what will happen, change it, run, and explain what came out.

#### [capstone#running-order] Who defends when

*Running order*

| # | Participant | Task and repository |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Clone it clean · 15 minutes

*Before the first defence*

Clone your public repository into a new folder and run one command from its README. If that fails here, it fails for the reviewer.

#### [capstone#now-presenting] Defence

*Now defending*

##### Questions and the live change

#### [capstone#review] What the room learned

*After the defences*

- **The strongest comparison.** Whose simpler alternative was hardest to beat, and what did that show?
- **The most common gap.** Which section of the README was thinnest across the room?
- **One surprise.** Which live change did not do what its author predicted?

#### [capstone#what-next] The follow-up task, and where this leads

*After the course*

- **Follow-up task, within two weeks.** Run your capstone model again on a second dataset, unchanged first, then with one change, and add both tables to your README
- **Write your expectation before you run.** The commit history shows the order
- **Next in the track.** AE-203 builds applications on language models: prompts, structured output, grounded answers. AE-205 serves and monitors a model
- **Later, for depth.** AE-310 for fine-tuning and small models; AE-408 for multimodal and speech systems

#### [capstone#thanks] Thank you

*SDAIA Academy*

Deep Learning and Generative AI Fundamentals
