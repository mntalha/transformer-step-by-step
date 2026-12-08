# Transformer, step by step

A tiny GPT-style transformer, built from scratch in NumPy, that you can watch work. Follow the sentence **`the cat says`** through every layer, see every number, and find out exactly where **Q, K and V** are made, used and mixed. Then watch the same model **learn** (forward, loss, backward, update) and **write** (one new word at a time, with a KV cache).

**▶ Three interactive walkthroughs**, each one self-contained file with no JavaScript and no installation:

| Page | What you follow |
|---|---|
| [**The forward pass**](https://mntalha.github.io/transformer-step-by-step/transformer_steps.html) | `the cat says` through every layer: 26 steps, four zoom-level drawings of the model |
| [**Training**](https://mntalha.github.io/transformer-step-by-step/training_steps.html) | shift by one, forward, loss, backward through every layer, update, repeat: 13 steps |
| [**Inference with a KV cache**](https://mntalha.github.io/transformer-step-by-step/inference_steps.html) | why only the **newest** word goes in: prefill, then one decode step, cache square by cache square: 13 steps |

You can also download [`transformer_steps.html`](transformer_steps.html), [`training_steps.html`](training_steps.html) or [`inference_steps.html`](inference_steps.html) and open it in any browser.

**Next:** the same machinery for images, in a separate repository: [**Vision Transformer, step by step**](https://github.com/mntalha/vision-transformer-step-by-step), with classification, object detection and segmentation.

![The decoder-only transformer in this repository, with the Python name of every intermediate table](images/architecture.png)

## Contents

- [What is in this repository](#what-is-in-this-repository)
- [Using the interactive pages](#using-the-interactive-pages)
- [Run it yourself](#run-it-yourself)
- [How a transformer works, in depth](#how-a-transformer-works-in-depth)
  1. [The job: guess the next token](#1-the-job-guess-the-next-token)
  2. [The whole machine](#2-the-whole-machine)
  3. [Tokens and IDs](#3-tokens-and-ids-steps-12)
  4. [Embeddings: where `(3, 8)` comes from](#4-embeddings-where-3-8-comes-from-step-3)
  5. [Positions](#5-positions-step-4)
  6. [Layer normalization](#6-layer-normalization-steps-5-14-and-22)
  7. [Self-attention in one head](#7-self-attention-in-one-head-steps-610)
  8. [Many heads in parallel](#8-many-heads-in-parallel-steps-612)
  9. [Residual connections](#9-residual-connections-steps-13-and-18)
  10. [The feed-forward network](#10-the-feed-forward-network-steps-1517)
  11. [Stacking blocks](#11-stacking-blocks-steps-1921)
  12. [From vectors to a word](#12-from-vectors-to-a-word-steps-2225)
  13. [Training: forward, loss, backward, update](#13-training-forward-loss-backward-update)
  14. [Inference and the KV cache](#14-inference-and-the-kv-cache)
  15. [Training vs inference](#15-training-vs-inference)
  16. [What runs in parallel?](#16-what-runs-in-parallel)
  17. [The shapes, step by step](#17-the-shapes-step-by-step)
  18. [Encoder–decoder transformers](#18-encoderdecoder-transformers)
  19. [What this toy simplifies](#19-what-this-toy-simplifies)
- [Further reading](#further-reading)

## What is in this repository

| File | What it does |
|---|---|
| [`transformer_steps.html`](transformer_steps.html) | The forward pass: four zoom-level drawings of the model and 26 steps with **Back** and **Next**. |
| [`training_steps.html`](training_steps.html) | Training: the loop and a forward ↓ / backward ↑ drawing, 13 steps with the real gradients and the loss curve. |
| [`inference_steps.html`](inference_steps.html) | Inference with a KV cache: the writing loop, the cache filling up square by square, and one head during a decode step. |
| [`tiny_transformer.py`](tiny_transformer.py) | The model, in about 350 lines of NumPy: tokenizer, embeddings, multi-head attention, feed-forward network, 2 blocks and the vocabulary readout, plus the **KV cache**, **backpropagation** (`backward`) and the **training loop** (`train`). `forward()` returns a trace that keeps every intermediate table, so you can inspect or debug any step. |
| [`transformer_explorer.py`](transformer_explorer.py) | Draws tables of numbers as SVG and builds the three pages with plain HTML and CSS. In a notebook, `show_steps`, `show_training` and `show_inference` display them inline. |
| [`transformer_visuals.py`](transformer_visuals.py) | Matplotlib diagrams: the decoder map, the inside of one attention head, attention heatmaps, the KV cache, the training loop and an encoder–decoder map. `python transformer_visuals.py` redraws the images in this README. |
| [`test_tiny_transformer.py`](test_tiny_transformer.py) | Checks that the KV cache gives exactly the same result as running everything again, that backpropagation matches finite differences, and that training works. |
| [`images/`](images) | The README images. |

## Using the interactive pages

- **Start with the overview.** It explains the whole structure in a few sentences.
- **Four drawings, one model.** **A** is the whole transformer. **B** zooms into one transformer block. **C** zooms into multi-head attention, the part where Q, K and V live. **D** zooms into the feed-forward network.
- **Press Next ▶.** The blue boxes show where the current step happens in every drawing at once. Finished parts of A turn green, and the Next button names the step that comes next. You can also click any box or numbered circle to jump to its step.
- **Watch V wait.** In C, Q and K are used right after they are made. V travels down a gray line and is only used at step 10.
- **Follow one word.** Pick `the`, `cat` or `says`; its row gets a yellow outline in every table, and the worked examples switch to that word.
- **Every step shows the real numbers:** the table before, the operation, the table after, how the shape changes and the Python expression that returns that table.
- **Training page:** blue boxes are the forward pass, **orange** boxes are the backward pass (gradients flowing from the loss back to the embeddings), green boxes are weights being updated.
- **Inference page:** drawing **B** is the KV cache itself, one square per word and head. Watch the prompt fill 3 columns at once, then each decode step add one column; squares outlined in blue are being read.

## Run it yourself

```bash
git clone https://github.com/mntalha/transformer-step-by-step.git
cd transformer-step-by-step
pip install -r requirements.txt
python transformer_explorer.py "the dog says"   # rebuilds all three pages for your own prompt
python transformer_visuals.py                   # redraws the README images
python -m pytest                                # optional: the checks in test_tiny_transformer.py (needs pytest)
```

The vocabulary has 10 tokens: `the`, `cat`, `dog`, `duck`, `says`, `meow`, `woof`, `quack`, `<bos>` and `<eos>`.

```python
from tiny_transformer import VOCAB, TinyTransformer, encode, train

model = TinyTransformer()                       # random but reproducible weights (seed 7)
trace = model.forward(encode("the cat says"))   # keeps every intermediate table

print(trace.embeddings.shape)                                # (3, 8): 3 words × 8 numbers
print(trace.blocks[0].attention.heads[0].weights.round(2))   # block 1, head 0: who looks at whom
print(VOCAB[trace.probabilities[-1].argmax()])               # the next-word guess

history = train(model)                          # 200 steps of forward → loss → backward → update
print(round(history[0], 2), "→", round(history[-1], 2))      # loss 2.73 → 0.28

cache = model.new_cache()                       # inference with a KV cache
step = model.forward(encode("the cat says"), cache)          # prefill: the whole prompt once
while VOCAB[step.probabilities[-1].argmax()] != "<eos>":
    word = VOCAB[step.probabilities[-1].argmax()]
    print(word)                                              # meow
    step = model.forward(encode(word), cache)                # decode: only the newest word goes in
```

In Jupyter or VS Code, `from transformer_explorer import show_steps, show_training, show_inference` and, for example, `show_steps(model, "the cat says")` show the pages inside the notebook; this needs IPython. To watch the arithmetic as it happens, set a breakpoint on `weights = softmax(masked_scores)` in `tiny_transformer.py` and debug any call to `model.forward(...)`.

---

## How a transformer works, in depth

The model in this repository has the same structure as GPT-2, just tiny enough to print every number:

| | This repository | GPT-2 small | GPT-3 |
|---|---|---|---|
| Vocabulary | 10 words | 50,257 tokens | 50,257 tokens |
| Numbers per token, `d_model` | 8 | 768 | 12,288 |
| Heads per block × numbers per head | 2 × 4 | 12 × 64 | 96 × 128 |
| Blocks | 2 | 12 | 96 |
| Feed-forward size | 16 | 3,072 | 49,152 |
| Longest input | 16 tokens | 1,024 tokens | 2,048 tokens |

The recipe is the same; only the tables are bigger.

### 1. The job: guess the next token

A decoder-only transformer, the GPT family, does one thing: given a list of tokens, it gives **every token in its vocabulary a probability of coming next**. Everything else is built by repeating that guess: to write text, pick a token, append it and ask again. Training changes the model's weights until the true next token gets a high probability.

### 2. The whole machine

```mermaid
flowchart TB
    text["text: the cat says"] --> ids["token IDs · (3,)"]
    ids --> emb["embedding lookup · (3, 8)"]
    emb --> pos["+ position vectors · (3, 8)"]
    pos --> b1["transformer block 1 · (3, 8)"]
    b1 --> b2["transformer block 2 · (3, 8)"]
    b2 --> ln["layer norm · (3, 8)"]
    ln --> logits["× W_vocab: scores · (3, 10)"]
    logits --> probs["softmax: probabilities · (3, 10)"]
    probs --> pick["last row: pick the next word"]
    pick -.->|append it and run again| text
```

> **The one idea to hold on to.** Inside the model, the sentence is a **table with one row per token** and `d_model` columns. Each row is that token's *vector*. Every block takes this table and returns an updated table of exactly the same shape. Only the last layer changes the shape, to one score per vocabulary word. For `the cat says` with `d_model = 8`, the table is `(3, 8)`: 3 rows × 8 columns.

Every transformer block has the same two halves, each wrapped in *normalize → work → add back*:

```mermaid
flowchart TB
    x["block input x · (3, 8)"] --> n1["layer norm"]
    n1 --> att["multi-head attention: tokens look at each other"]
    att --> add1(("+"))
    x -->|shortcut| add1
    add1 --> n2["layer norm"]
    n2 --> ffn["feed-forward: each token on its own · 8 → 16 → 8"]
    ffn --> add2(("+"))
    add1 -->|shortcut| add2
    add2 --> y["block output · (3, 8)"]
```

### 3. Tokens and IDs (steps 1–2)

A tokenizer cuts text into **tokens** from a fixed vocabulary, and each token's position in that vocabulary is its **ID**. Here every token is a whole word, so `the cat says` becomes `[0, 1, 4]`, shape `(3,)`: a list of 3 numbers. Real models use pieces of words (GPT-2 uses byte-pair encoding), so they can spell any word out of known pieces.

An ID is an **address, not a quantity**: token 4 is not "twice" token 2. It only says which row of a table to read next.

### 4. Embeddings: where `(3, 8)` comes from (step 3)

The model owns an **embedding table** `E` of shape `(vocabulary size, d_model) = (10, 8)`: one learnable row of 8 numbers per token. Embedding is just a lookup:

```text
X = E[ids]        # copy rows 0, 1 and 4  →  (3, 8)
```

`(3, 8)` is therefore *3 tokens × 8 numbers that describe each token*. The numbers start random; training slowly moves them so that tokens used in similar ways get similar rows. A lookup gives the same result as multiplying a one-hot vector by `E`, which is why it can be trained like any other weight.

### 5. Positions (step 4)

Attention compares rows with dot products, and a dot product doesn't know where a row sits in the sentence. So the model adds a **position vector** to each row:

```text
X = E[ids] + P[0:T]     # P is a learned (16, 8) table: one row per position, up to 16 tokens
```

Now `cat` at position 1 and `cat` at position 2 are different vectors. GPT-2 learns `P` exactly like this. The original Transformer used fixed sine and cosine waves instead, and many recent models rotate Q and K by an angle that depends on the position (RoPE).

### 6. Layer normalization (steps 5, 14 and 22)

Before each half of a block, every row is rescaled **on its own** to average 0 and spread 1:

```text
LN(x) = (x − mean(x)) / sqrt(var(x) + ε)      # computed over the 8 numbers of one row
```

Real models then multiply by a learned gain and add a learned bias for each feature; this toy leaves them out. Normalizing keeps the numbers in a steady range however many layers they pass through. Like GPT-2, this model normalizes **before** each half (*pre-norm*) and once more before the readout. The original Transformer normalized **after** each residual addition (*post-norm*).

### 7. Self-attention in one head (steps 6–10)

Attention is the only place where tokens exchange information. Every row asks a question of the rows before it, and of itself:

![Inside one attention head: Q and K decide where to look, V carries what is copied](images/inside_one_head.png)

*In the picture, `u` is the block's normalized input, `trace.blocks[0].normalized`.*

1. **Project (step 6).** Three weight matrices of shape `(d_model, d_head) = (8, 4)` turn every row into three new vectors:

   ```text
   Q = X · W_Q     # query: what this token is looking for      (3, 4)
   K = X · W_K     # key:   how this token describes itself     (3, 4)
   V = X · W_V     # value: what this token passes on if chosen (3, 4)
   ```

   Shapes multiply like `(3, 8) × (8, 4) → (3, 4)`: the inner 8s must match and disappear.

2. **Score (step 7).** Compare every query with every key using a dot product:

   ```text
   S = Q · Kᵀ / √d_head          # (3, 4) × (4, 3) → (3, 3);  S[i, j] = how well token j matches token i's question
   ```

   Rows are the tokens that are looking; columns are the tokens being looked at. The division by √4 = 2 matters: the dot product of two random vectors spreads out more as they get longer (by about √d), and very large scores would make softmax all-or-nothing, which stops learning.

3. **Mask (step 8).** Set `S[i, j] = −∞` whenever `j > i`. Every position is trained to predict the token *after* it, so seeing later tokens would be cheating. Thanks to the mask, one pass over a sentence trains all of its positions at the same time.

4. **Softmax (step 9).** Turn each row into positive weights that add up to 1:

   ```text
   A[i, j] = exp(S[i, j]) / Σ_k exp(S[i, k])      # exp(−∞) = 0, so hidden tokens get exactly 0%
   ```

5. **Mix (step 10).** Each output row is a weighted average of the value rows:

   ```text
   O = A · V        # (3, 3) × (3, 4) → (3, 4)
   ```

All together: **Attention(Q, K, V) = softmax(Q Kᵀ / √d + mask) · V**.

**A worked example from this model** (block 1, head 0, random weights): the row for `cat` takes 42% from `the`, 58% from itself and 0% from the later word `says`. The row for `says` mixes 34% `the`, 18% `cat` and 48% `says`.

![Attention weights of the two heads in block 1](images/attention_heads.png)

Notice the order: **Q and K are used first**, to decide *where* to look. **V waits** until the last step, where it decides *what* gets copied. That is why drawing C in the interactive page sends V down a separate line to step 10. 3Blue1Brown's video draws the same grid flipped, with the queries along the top; there each *column* adds up to 100%, and the hidden cells sit below the diagonal.

### 8. Many heads in parallel (steps 6–12)

One head is one way of looking. **Multi-head attention** runs `H` heads side by side, each with its own `W_Q`, `W_K` and `W_V`:

```text
MultiHead(X) = Concat(head_0, …, head_{H−1}) · W_O
```

```mermaid
flowchart TB
    xn["normalized x · (3, 8)"]
    subgraph h0["head 0, with its own weights"]
        q0["Q = x · W_Q"] --> s0["Q · Kᵀ / √4"]
        k0["K = x · W_K"] --> s0
        s0 --> m0["mask later words"] --> p0["softmax"] --> o0["weights · V"]
        v0["V = x · W_V"] --> o0
    end
    subgraph h1["head 1, with its own weights"]
        q1["Q = x · W_Q"] --> s1["Q · Kᵀ / √4"]
        k1["K = x · W_K"] --> s1
        s1 --> m1["mask later words"] --> p1["softmax"] --> o1["weights · V"]
        v1["V = x · W_V"] --> o1
    end
    xn --> q0 & k0 & v0 & q1 & k1 & v1
    o0 --> cat["concat · (3, 8)"]
    o1 --> cat
    cat --> wo["× W_O: attention update · (3, 8)"]
```

- Every head reads the **same input**, but its own weights let it look for something different. In trained models, heads specialize: one might look at the previous token, another at a matching earlier word.
- **No head needs another head's result**, so all heads are computed at the same time. In NumPy that is one batched multiplication: stack the head weights as `(H, 8, 4)`, and `X @ W_Q` returns `(H, 3, 4)`. Libraries such as PyTorch usually store a single `(8, 8)` matrix and cut its output columns into heads; the numbers are the same.
- The head size is chosen as `d_head = d_model / H` (here 8 / 2 = 4), so gluing the heads side by side gives `(3, 8)` again: columns 0–3 come from head 0 and columns 4–7 from head 1 (step 11).
- Finally `W_O`, shape `(8, 8)`, mixes what the heads found into one **attention update** per token (step 12). This is the first and only moment the heads meet.

### 9. Residual connections (steps 13 and 18)

A block never replaces its input; it **adds** to it:

```text
x = x + MultiHead(LN(x))     # step 13
x = x + FFN(LN(x))           # step 18
```

Think of each row as a running notebook page, often called the *residual stream*: every sub-layer reads the page and writes a small update onto it. These shortcuts also give gradients a direct path through many layers, which is a big reason deep stacks of blocks can be trained at all.

### 10. The feed-forward network (steps 15–17)

```text
FFN(h) = ReLU(h · W_in) · W_out      # W_in: (8, 16), W_out: (16, 8)
```

The same two-layer network is applied to **every row separately**. Attention moves information *between* tokens; the feed-forward network processes each token's information *on its own*. The hidden layer is 4 × `d_model` wide, as in GPT-2 and GPT-3, and ReLU (set negative numbers to 0) is the bend that lets it learn more than straight-line rules; GPT models use GELU, a smooth version of ReLU. Without biases, attention has 4·d² weights per block (`W_Q`, `W_K`, `W_V`, `W_O`) and the feed-forward network has 8·d², so about **two thirds of every block's weights** live here.

### 11. Stacking blocks (steps 19–21)

All blocks have the same structure but their **own weights**, and they run one after another, because block 2 needs block 1's output. Later blocks see rows that already carry context from earlier tokens, so they can build on what earlier blocks found. The interactive page shows block 1 in 14 detailed steps and block 2 in 3 summary steps.

### 12. From vectors to a word (steps 22–25)

```text
logits = LN(x) · W_vocab      # W_vocab: (8, 10)  →  (3, 10): one score per vocabulary word for every row
p      = softmax(logits)      # each row becomes probabilities that add up to 1
```

Every row scores the token that comes **after** it: row `the` scores what follows "the", row `cat` what follows "the cat", and the **last row** what follows the whole prompt. *Greedy* decoding takes the most likely token; *sampling* draws one according to the probabilities, often reshaped with a temperature or top-p. GPT-2 reuses the embedding table here (`W_vocab = Eᵀ`, called weight tying); this toy keeps a separate matrix.

With random weights this model guesses `duck` (21%) after `the cat says`: the machinery works, but the knowledge is missing. After training (section 13) it says `meow` with 98.7%.

### 13. Training: forward, loss, backward, update

![Training: the forward pass goes down, the gradients go back up, every weight takes a small step, and the loss falls](images/training.png)

Training uses sentences as their own answer key. The input is the sentence without its last token, and the targets are the same tokens shifted by one:

```text
input:   the   cat   says   meow
target:  cat   says  meow   <eos>
```

Because of the mask, row `cat` cannot peek at `says`, so **one forward pass asks 4 questions at once**, one per row, and every answer is known. One training step has four parts:

1. **Forward pass.** Run the input through the model exactly as in steps 1–24: a `(4, 10)` table of probabilities, one row per position.
2. **Loss.** For each row, take `−log p(right next token)`: near 0 when the model is sure and right, large when the right token gets a small probability. The loss is the average over all rows. With random weights it is 2.73 (guessing evenly among 10 words would give `log 10 ≈ 2.30`).
3. **Backward pass (backpropagation).** Walk the forward pass in reverse, from the loss back to the embedding tables. Every box receives the gradient at its output ("how much the loss changes if this number changes") and the chain rule turns it into two things: the gradient at its **input**, which is passed further back, and the gradient of every **weight** inside it, which has the same shape as that weight.
4. **Update.** Every weight takes a small step against its gradient: `w ← w − 0.5 × gradient`. That is plain gradient descent with a learning rate of 0.5; real models use Adam, but the idea is the same.

The backward rules for each box, as implemented in `backward()`:

| Box, forward | Gradient passed back to its input | Gradient of its weights |
|---|---|---|
| softmax + cross-entropy | `d_logits = (p − right) ÷ rows`: the guess minus the answer | — |
| `logits = h · W_vocab` | `d_h = d_logits · W_vocabᵀ` | `d_W_vocab = hᵀ · d_logits` |
| layer norm | `(g − mean(g) − x̂ · mean(g · x̂)) ÷ σ`, row by row | — |
| residual `y = x + f(x)` | `d_x = d_y + (the gradient through f)`: the shortcut passes the gradient straight back | — |
| feed-forward `ReLU(x · W_in) · W_out` | back through `W_out`, zero where ReLU was off, back through `W_in` | `d_W_out = hiddenᵀ · d_y`, `d_W_in = xᵀ · d_pre` |
| attention, per head | softmax: `d_s = a ⊙ (d_a − Σ d_a ⊙ a)`; then `d_q = d_s · K ÷ √d`, `d_k = d_sᵀ · Q ÷ √d`, `d_v = aᵀ · d_context` | `d_W_q = xᵀ · d_q`, `d_W_k = xᵀ · d_k`, `d_W_v = xᵀ · d_v`, `d_W_o = joinedᵀ · d_y` |
| embedding lookup + position | each row's gradient goes back to the table row it was copied from | `d_E[id] += d_row`, `d_P[i] += d_row` |

One training step by hand:

```python
from tiny_transformer import TinyTransformer, backward, encode, next_token_loss

model = TinyTransformer()
ids = encode("the cat says meow <eos>")
trace = model.forward(ids[:-1])                     # 1. forward: every token but the last
loss = next_token_loss(trace, ids[1:]).mean()       # 2. loss: −log p(right next token), averaged → 2.32
grads = backward(model, trace, ids[1:]).weights     # 3. backward: a gradient for each of the 1,312 weights
for name, w in model.parameters().items():
    w -= 0.5 * grads[name]                          # 4. update: one small step downhill → loss 1.94
```

`train(model)` repeats this 200 times on all 3 sentences together (12 rows, one batch), and the loss falls from **2.73 to 0.28**. The tests check `backward` against finite differences: nudging any weight by ±0.000001 changes the loss exactly as its gradient predicts.

The loss cannot reach 0: after `the`, the sentences continue with `cat`, `dog` and `duck`, so the best possible answer there is 33% each, and the lowest possible loss is `3 · log 3 ÷ 12 ≈ 0.275`. What the trained model predicts:

| After | Prediction |
|---|---|
| `the` | cat 33%, dog 33%, duck 33% |
| `the cat says` | **meow 98.7%** |
| `the dog says` | **woof 98.6%** |
| `the duck says` | **quack 98.5%** |
| `the cat says meow` | **`<eos>` 99.6%** |

Nobody told the model where to look, yet it learned that too: to pick the sound after `says`, the `says` row must find the animal at position 1, and averaged over the three sentences, block 2, head 1 now puts **80%** of that row's attention there (59% before training). The [training page](https://mntalha.github.io/transformer-step-by-step/training_steps.html) shows every gradient table of one step, the loss curve and this attention change.

### 14. Inference and the KV cache

**Do we feed all the inputs again for every new word, or is the last one enough?** With a **KV cache**, the newest token alone is enough, and the prediction is exactly the same.

The new token still needs the earlier ones: its query is compared with their keys, and their values are mixed into its row. But no token may look at a later one, so appending a word never changes anything computed for the earlier words. Their K and V rows, in every head of every block, stay exactly the same. So the model stores them once and, at each step, computes only the new token's row:

```text
without a cache:   the cat says        → table (3, 8), attention (3, 3) → meow
                   the cat says meow   → table (4, 8), attention (4, 4) → <eos>   rows 0–2 again: identical
with a KV cache:   the cat says        → table (3, 8), attention (3, 3) → meow    prefill: the cache holds 3 rows
                   meow                → table (1, 8), attention (1, 4) → <eos>   decode: the cache grows to 4
```

![Without a cache, all 4 rows are computed again although rows 0-2 are the same as before; with a KV cache only the new row is computed, using the stored keys and values](images/kv_cache.png)

Inference has two phases:

- **Prefill.** The whole prompt goes through in one pass, all rows in parallel, exactly like steps 1–24. Every head of every block stores its K and V rows in the cache. Only the last row's probabilities are used, to pick the first new word.
- **Decode, once per new word.** The picked word goes in **alone**, at the next position (here position 3). In every block: layer norm → every head makes q, k and v for this one row → k and v are appended to the cache → q is compared with **all** the cached keys → softmax → mix **all** the cached values → glue the heads, `W_O`, add back, feed-forward. No mask is needed: everything in the cache comes before the new word. The output is one row of scores: pick a word and repeat until `<eos>`.

Only **K and V** are cached, not Q: a token's query is used once, for its own row. Each block has its own cache, because each block makes K and V from its own input; block 2's cache stays valid because block 1's outputs for the earlier tokens never change either. In `tiny_transformer.py`, `KVCache` holds one `LayerCache` per block, with `keys[h]` and `values[h]` of shape `(tokens so far, 4)` for each head:

```python
import numpy as np
from tiny_transformer import TinyTransformer, encode, train

model = TinyTransformer()
train(model)
cache = model.new_cache()
prefill = model.forward(encode("the cat says"), cache)   # 3 rows go in; cache.length == 3
step = model.forward(encode("meow"), cache)              # 1 row goes in, at position 3; cache.length == 4
full = model.forward(encode("the cat says meow"))        # no cache: all 4 rows again
assert np.allclose(step.logits[-1], full.logits[-1])     # the same prediction: <eos>
```

What the cache saves, and what it costs:

| | Without a cache | With a KV cache |
|---|---|---|
| Rows through the model for a 100-token prompt and 100 new tokens | 100 + 101 + … + 199 = 14,950 | 100 + 99 = 199 |
| Attention for each new token | a full `(n, n)` grid | one `(1, n)` row |
| Extra memory | none | a k and a v for every token, in every head of every block |

| Model | Numbers kept per token | At 16 bits | A full context |
|---|---|---|---|
| This toy | 2 × 2 blocks × 2 heads × 4 = 32 | 64 bytes | 16 tokens: 1 KB |
| GPT-2 small | 2 × 12 × 12 × 64 = 18,432 | 36 KB | 1,024 tokens: 36 MB |
| GPT-3 | 2 × 96 × 96 × 128 = 2,359,296 | 4.5 MB | 2,048 tokens: 9 GB |

That is why long chats need a lot of GPU memory, and why many newer models let several heads share one K and V (multi-query and grouped-query attention) to shrink the cache. The [inference page](https://mntalha.github.io/transformer-step-by-step/inference_steps.html) fills the cache square by square.

### 15. Training vs inference

| | Training | Inference |
|---|---|---|
| Input | whole sentences: inputs, and targets shifted by one | a prompt, then one new token at a time |
| Forward pass | all positions at once, in parallel | prefill: all prompt positions at once; decode: one row per new token |
| Which rows are used | every row, each with its own answer | only the last row, to pick the next token |
| Backward pass | yes: a gradient for every weight | no |
| Weights | change after every step | fixed |
| KV cache | not needed: everything is in one pass | yes: K and V of every earlier token |
| What the model sees | always the true earlier tokens (*teacher forcing*) | its own earlier picks |

Both use the same weights and the same forward pass; training adds the loss, the backward pass and the update, and inference adds the cache and the loop.

### 16. What runs in parallel?

| | In parallel? | Why |
|---|---|---|
| Heads in one block | Yes | They don't use each other's results until the glue step. |
| Positions in one pass | Yes | Every step is a matrix product over all rows at once: training and prefill. |
| Blocks | No | Each block needs the previous block's output. |
| Generated tokens | No | Each new token needs the tokens before it; with a KV cache, each decode step is a single row. |

So training and prefill are parallel across positions, while generation is sequential across tokens.

### 17. The shapes, step by step

| Step | What happens | Shape afterwards |
|---|---|---|
| 1–2 | split the sentence, look up each token's ID | `(3,)` |
| 3 | copy each token's row from the embedding table | `(3, 8)` |
| 4 | add a position row | `(3, 8)` |
| 5 | layer norm | `(3, 8)` |
| 6 | **every head** makes Q, K and V | `(3, 4)` each |
| 7–9 | **every head** scores each pair, masks later tokens, applies softmax | `(3, 3)` per head |
| 10 | **every head** mixes its V rows | `(3, 4)` per head |
| 11–12 | glue the heads side by side, then × `W_O` | `(3, 8)` |
| 13 | add the attention update back | `(3, 8)` |
| 14–18 | layer norm, 8 → 16, ReLU, 16 → 8, add back | `(3, 8)` |
| 19–21 | block 2: the same recipe with its own weights | `(3, 8)` |
| 22–23 | layer norm, then × `W_vocab` | `(3, 10)` |
| 24 | softmax on each row | `(3, 10)` |
| 25 | pick the best token in the last row | 1 token |
| 26 | append it and run everything again | `(4, 8)` |
| 26, with a KV cache | only the new token goes in; every head reads the 4 cached keys and values | `(1, 8)`, attention `(1, 4)` per head |

### 18. Encoder–decoder transformers

The original Transformer was built for translation and has **two** stacks:

```mermaid
flowchart LR
    src["source: the cat says"] --> enc["encoder blocks: unmasked self-attention + feed-forward"]
    enc --> mem["memory: one vector per source token"]
    tgt["reply so far: #lt;bos#gt; meow"] --> dec1["decoder: masked self-attention"]
    dec1 -->|Q| cross["cross-attention"]
    mem -->|K and V| cross
    cross --> dec2["feed-forward"] --> out["scores for the next reply token"]
```

- The **encoder** reads the whole source with *unmasked* self-attention, because every source word is known in advance.
- Each **decoder** block adds a **cross-attention** layer: Q comes from the decoder, while K and V come from the encoder's output. Its attention table has one row per reply token and one column per source token.
- BERT-style models keep only the encoder; GPT-style models, like this repository, keep only the decoder.

### 19. What this toy simplifies

- No biases in the linear layers, and layer norm without a learned gain or bias.
- No dropout and no batch dimension: training runs the 3 sentences one after another and adds up their gradients.
- ReLU instead of GELU, and a separate output matrix instead of reusing the embedding table.
- Learned absolute positions (as in GPT-2) rather than rotary embeddings.
- A 10-word, word-level vocabulary and 3 training sentences.
- Plain gradient descent with a fixed learning rate, instead of Adam with warm-up and a decaying learning rate.
- The forward-pass page uses random weights, so it shows *how* the numbers move, not trained knowledge; the training page trains them, and the inference page uses the trained model.

## Further reading

- Vaswani et al., 2017, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762): the original Transformer.
- 3Blue1Brown, [*Attention in transformers, step-by-step*](https://www.youtube.com/watch?v=eMlx5fFNoYc): the visual intuition this project follows.
- Jay Alammar, [*The Illustrated Transformer*](https://jalammar.github.io/illustrated-transformer/).
- Radford et al., 2019, [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): GPT-2.
- Brown et al., 2020, [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165): GPT-3.
- Shazeer, 2019, [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150): multi-query attention, a smaller KV cache.
- Ainslie et al., 2023, [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*](https://arxiv.org/abs/2305.13245): grouped-query attention.
- The companion repository, [*Vision Transformer, step by step*](https://github.com/mntalha/vision-transformer-step-by-step): the same blocks reading images, for classification, detection and segmentation.
