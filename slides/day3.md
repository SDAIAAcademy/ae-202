---
course: "Deep Learning and Generative AI Fundamentals"
code: "AE-202"
version: "2027.8.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-202/slides/day3.html"
---

# Deep Learning and Generative AI Fundamentals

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
