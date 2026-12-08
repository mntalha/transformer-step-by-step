"""Drawing helpers for the notebooks and the README images; all model computations live in tiny_transformer.

Run `python transformer_visuals.py` to redraw every picture in images/.
"""

from collections.abc import Sequence
from pathlib import Path
from textwrap import shorten

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch, Rectangle

from tiny_transformer import (
    EXAMPLES, AttentionTrace, ForwardTrace, HeadTrace, TinyTransformer, encode, train,
)


INK = "#263849"
INPUT, ENCODER, DECODER, CROSS, FF, OUT = (
    "#e9edf1", "#dcebf8", "#ffdfb8", "#e7ddf7", "#d6efdf", "#fff1b8"
)


def _box(ax: Axes, x: float, y: float, title: str, detail: str, fill: str) -> None:
    ax.add_patch(FancyBboxPatch(
        (x - 1.85, y - 0.33), 3.7, 0.66, boxstyle="round,pad=0,rounding_size=0.1",
        facecolor=fill, edgecolor=INK, linewidth=1.2,
    ))
    ax.text(x, y - 0.10, title, ha="center", va="center", color=INK, weight="bold", fontsize=11)
    ax.text(x, y + 0.15, detail, ha="center", va="center", color=INK, fontsize=9)


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops={
        "arrowstyle": "-|>", "color": INK, "lw": 1.4, "shrinkA": 0, "shrinkB": 0,
    })


def decoder_map(trace: ForwardTrace) -> None:
    """Draw a decoder block and align its operations with arrays from this pass."""
    fig, ax = plt.subplots(figsize=(9.0, 5.6), layout="constrained")
    ax.set(xlim=(0, 9.5), ylim=(5.65, -0.5))
    ax.set_axis_off()
    fig.suptitle("A decoder-only transformer: follow one forward pass", weight="bold")
    x = 2.6
    ax.text(x, -0.28, "Operation", ha="center", weight="bold")
    ax.text(5.05, -0.28, "Inspect in Python   (b = trace.blocks[0])", weight="bold")
    ax.add_patch(Rectangle((0.08, 0.95), 4.65, 3.46, facecolor="#f6f7f9", edgecolor="#adb7c1"))
    ax.text(0.25, 1.16, f"BLOCK x {len(trace.blocks)}", fontsize=9, weight="bold", color=INK)

    block = trace.blocks[0]
    _box(ax, x, 0.3, "IN   Token + position", "Add the two embeddings for each row", INPUT)
    _box(ax, x, 1.66, "D   Masked self-attention",
         f"Normalize, run {len(block.attention.heads)} heads, join, project", DECODER)
    _box(ax, x, 3.17, "FF   Feed-forward network", "Normalize, expand, ReLU, project back", FF)
    _box(ax, x, 5.0, "OUT   Vocabulary readout", "Final normalization, projection, softmax", OUT)

    for top, bottom in [(0.63, 1.33), (1.99, 2.25), (2.51, 2.84),
                        (3.50, 3.76), (4.02, 4.67)]:
        _arrow(ax, (x, top), (x, bottom))
    for split, merge in [(1.24, 2.38), (2.68, 3.89)]:
        ax.plot([x, 0.45, 0.45], [split, split, merge], "--", color=INK, lw=1.2)
        _arrow(ax, (0.45, merge), (x - 0.14, merge))
        ax.text(x, merge, "+", ha="center", va="center", color=INK, weight="bold",
                bbox={"boxstyle": "circle,pad=0.13", "facecolor": "white", "edgecolor": INK})

    for y, name, array in [
        (0.30, "trace.embeddings", trace.embeddings),
        (1.66, "b.attention.heads[0].weights", block.attention.heads[0].weights),
        (2.38, "b.after_attention", block.after_attention),
        (3.17, "b.ff_hidden", block.ff_hidden),
        (3.89, "b.output", block.output),
        (4.90, "trace.logits", trace.logits),
        (5.20, "trace.probabilities[-1]", trace.probabilities[-1]),
    ]:
        ax.text(5.05, y, f"{name}  {array.shape}", va="center", family="monospace", fontsize=10)


def head_map(attention: AttentionTrace, head_index: int) -> None:
    """Unfold box D: Q and K set the weights; V supplies what is carried forward."""
    head = attention.heads[head_index]
    fig, ax = plt.subplots(figsize=(9.2, 4.9), layout="constrained")
    ax.set(xlim=(0, 12.2), ylim=(5.57, -0.15))
    ax.set_axis_off()
    fig.suptitle(f"Inside D: follow head {head_index} of {len(attention.heads)}", weight="bold")
    _box(ax, 6.1, 0.30, "Normalized token rows", "u = reference.normalized", INPUT)
    for x, name, matrix, array in [(2.1, "Queries (Q)", "w_q", head.q),
                                    (6.1, "Keys (K)", "w_k", head.k),
                                    (10.1, "Values (V)", "w_v", head.v)]:
        _box(ax, x, 1.48, name, f"u @ {matrix}[{head_index}]   {array.shape}", DECODER)
        _arrow(ax, (6.1, 0.63), (x, 1.15))
    _box(ax, 4.1, 2.68, "Attention weights", f"Scale Q @ K.T, mask, softmax   {head.weights.shape}", DECODER)
    _arrow(ax, (2.1, 1.81), (3.7, 2.35))
    _arrow(ax, (6.1, 1.81), (4.5, 2.35))
    _box(ax, 6.1, 3.88, "Message from this head", f"weights @ V = context   {head.context.shape}", DECODER)
    _arrow(ax, (4.1, 3.01), (5.6, 3.55))
    _arrow(ax, (10.1, 1.81), (6.7, 3.55))
    if len(attention.heads) > 1:
        _box(ax, 10.1, 3.88, "From the other heads", "Their own context vectors", DECODER)
        _arrow(ax, (10.1, 4.21), (6.7, 4.80))
    _box(ax, 6.1, 5.13, "Join heads, then project", f"joined @ w_o   {attention.output.shape}", DECODER)
    _arrow(ax, (6.1, 4.21), (6.1, 4.80))


def encoder_decoder_map(source_text: str, target_text: str) -> None:
    """Draw the two paths wired in notebook 4, including the two inputs to cross-attention."""
    fig, ax = plt.subplots(figsize=(9.0, 6.1), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(5.95, -0.55))
    ax.set_axis_off()
    fig.suptitle("One encoder block, one decoder block", weight="bold")
    left, right = 2.15, 7.85
    ax.text(left, -0.30, "ENCODER  /  source", ha="center", weight="bold")
    ax.text(right, -0.30, "DECODER  /  reply prefix", ha="center", weight="bold")

    _box(ax, left, 0.30, "IN   Source token + position", shorten(source_text, 32, placeholder="..."), INPUT)
    _box(ax, right, 0.30, "IN   Target token + position", shorten(target_text, 32, placeholder="..."), INPUT)
    _box(ax, left, 1.35, "E   Unmasked self-attention", "encoded.attention", ENCODER)
    _box(ax, right, 1.35, "D   Masked self-attention", "self_read", DECODER)
    _box(ax, left, 2.40, "FF   Feed-forward network", "encoded.ff_output + residual", FF)
    _box(ax, left, 3.45, "Encoder memory", "memory = layer_norm(encoded.output)", INPUT)
    _box(ax, right, 3.45, "X   Cross-attention", "cross_attention.forward(query_states, memory)", CROSS)
    _box(ax, right, 4.50, "FF   Feed-forward network", "block.feed_forward in finish_decoder", FF)
    _box(ax, right, 5.55, "OUT   Vocabulary readout", "Final norm, logits, then probs", OUT)

    for x, levels in [(left, [0.30, 1.35, 2.40, 3.45]), (right, [0.30, 1.35, 3.45, 4.50, 5.55])]:
        for top, bottom in zip(levels, levels[1:]):
            _arrow(ax, (x, top + 0.33), (x, bottom - 0.33))
    _arrow(ax, (left + 1.85, 3.45), (right - 1.85, 3.45))
    ax.text(5.0, 3.31, "K and V", ha="center", weight="bold", color=INK)
    ax.text(right + 0.14, 2.43, "Q from normalized\ndecoder rows", va="center", color=INK)
    ax.text(0.34, 4.38, "Locate a heatmap in the debugger", weight="bold", color=INK)
    for y, label in [(4.75, "E   encoded.attention.heads[0].weights"),
                     (5.09, "D   self_read.heads[0].weights"), (5.43, "X   cross.heads[0].weights")]:
        ax.text(0.34, y, label, family="monospace", color=INK, fontsize=9)


def attention_panel(ax: Axes, head: HeadTrace, queries: Sequence[str], keys: Sequence[str]) -> None:
    """Show one traced head on a fixed probability scale, distinguishing masked entries."""
    blocked = np.isneginf(head.masked_scores)
    weights = np.ma.array(head.weights, mask=blocked)
    ax.imshow(weights, vmin=0, vmax=1, cmap=plt.get_cmap("Blues").with_extremes(bad="#dedfe3"))
    ax.set_xticks(range(len(keys)), [f"{i}: {word}" for i, word in enumerate(keys)],
                  rotation=35 if len(keys) > 3 else 0)
    ax.set_yticks(range(len(queries)), [f"{i}: {word}" for i, word in enumerate(queries)])
    for (i, j), p in np.ndenumerate(head.weights):
        ax.text(j, i, "mask" if blocked[i, j] else f"{p:.2f}", ha="center", va="center",
                color="white" if p > 0.55 else INK)


BLUE, ORANGE = "#0969da", "#bc4c00"


def kv_cache_map(model: TinyTransformer, prompt: str, new_word: str, block: int = 0, head: int = 0) -> None:
    """The newest word's attention row, computed without a cache (all rows again) and with a KV cache (one row)."""
    words = [*prompt.split(), new_word]
    ids = encode(" ".join(words))
    n = len(words)
    full = model.forward(ids).blocks[block].attention.heads[head]
    cache = model.new_cache()
    model.forward(ids[:-1], cache)
    step = model.forward(ids[-1:], cache).blocks[block].attention.heads[head]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained",
                                      gridspec_kw={"width_ratios": [1, 1.25]})
    fig.suptitle(f"Picking the word after “{new_word}”: block {block + 1}, head {head}", weight="bold")

    attention_panel(left, full, words, words)
    left.add_patch(Rectangle((-0.5, -0.5), n, n - 1, facecolor="white", alpha=0.55, hatch="//",
                             edgecolor="#8c959f", linewidth=0))
    left.text((n - 1) / 2, (n - 2) / 2, f"rows 0–{n - 2}: the same\nas in the last step\n(wasted work)",
              ha="center", va="center", color=INK, weight="bold", fontsize=9,
              bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "#8c959f"})
    left.set_title(f"Without a cache: all {n} words go in again\n{n} × {n} grid", fontsize=10.5)
    left.set(xlabel="Key (read from)", ylabel="Query (reader)")

    attention_panel(right, step, [new_word], words)
    right.set_yticks([0], [f"{n - 1}: {new_word}"])
    right.set_ylim(1.6, -0.5)
    right.set_title(f"With a KV cache: only “{new_word}” goes in\n1 × {n} row: the same numbers", fontsize=10.5)
    right.set_xlabel("Key (read from)")
    for j in range(n):
        stored = j < n - 1
        right.add_patch(FancyBboxPatch((j - 0.42, 0.72), 0.84, 0.62, boxstyle="round,pad=0,rounding_size=0.08",
                                       facecolor="#dafbe1" if stored else "#0969da", edgecolor="#1a7f37",
                                       linewidth=1.2, clip_on=False))
        right.text(j, 1.03, "K V", ha="center", va="center", fontsize=9,
                   color=INK if stored else "white", weight="bold")
    right.text(-0.62, 1.03, "cache", ha="right", va="center", fontsize=9, color=INK)
    right.text((n - 1) / 2, 1.52, f"green: k and v stored earlier, read from the cache · blue: “{new_word}” adds its own",
               ha="center", va="center", fontsize=8.5, color=INK)


def training_map(history: Sequence[float], floor: float | None = None) -> None:
    """The training loop: forward down, loss, backward up, update; and the loss over the training steps."""
    fig, (ax, chart) = plt.subplots(1, 2, figsize=(10.6, 4.6), layout="constrained",
                                    gridspec_kw={"width_ratios": [1.1, 1]})
    fig.suptitle("Training: forward ↓, loss, backward ↑, update, repeat", weight="bold")
    ax.set(xlim=(-0.4, 6.0), ylim=(5.15, -0.55))
    ax.set_axis_off()
    x = 2.8
    stages = [(0.3, "Token + position", "two embedding tables", INPUT),
              (1.25, "Block 1", "attention + feed-forward", DECODER),
              (2.2, "Block 2", "attention + feed-forward", DECODER),
              (3.15, "Readout", "normalize, W_vocab, softmax", OUT),
              (4.1, "Loss", "−log p(the right next word)", "#ffd8d3")]
    for y, title, detail, fill in stages:
        _box(ax, x, y, title, detail, fill)
    for (top, *_), (bottom, *_) in zip(stages, stages[1:]):
        _arrow(ax, (x, top + 0.33), (x, bottom - 0.33))
    for start, end, color, xs, label in [((0.3, 0.1), (0.3, 4.3), BLUE, 0.3, "forward"),
                                         ((5.3, 4.3), (5.3, 0.1), ORANGE, 5.3, "backward")]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.4})
        ax.text(xs, 2.2, label, rotation=90, ha="center", va="center", color=color, weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.text(x, 4.75, "update every weight:  w ← w − learning rate × gradient", ha="center", color="#1a7f37",
            weight="bold", fontsize=10)
    ax.text(x, -0.35, "inputs “the cat says meow” → targets “cat says meow <eos>”", ha="center",
            color=INK, fontsize=9.5)

    chart.plot(range(len(history)), history, color=BLUE, lw=2)
    if floor is not None:
        chart.axhline(floor, ls="--", color=ORANGE, lw=1.2)
        chart.text(len(history) - 1, floor + 0.08, f"lowest possible: {floor:.3f}", ha="right", color=ORANGE)
    chart.set(xlabel="training step", ylabel="loss (average −log p)", ylim=(0, max(history) * 1.08),
              title=f"{len(history)} steps on {len(EXAMPLES)} sentences: {history[0]:.2f} → {history[-1]:.2f}")
    chart.grid(alpha=0.3)
    for side in ("top", "right"):
        chart.spines[side].set_visible(False)


def save_readme_images(folder: str | Path = "images") -> list[Path]:
    """Redraw every README picture from a fresh model (seed 7)."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    text = "the cat says"
    words = text.split()
    trace = TinyTransformer().forward(encode(text))
    trained = TinyTransformer()
    history = train(trained)
    floor = 3 * np.log(3) / sum(len(s.split()) - 1 for s in EXAMPLES)    # after "the", 3 equally likely animals

    def attention_heads() -> None:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
        for h, ax in enumerate(axes):
            attention_panel(ax, trace.blocks[0].attention.heads[h], words, words)
            ax.set(title=f"Block 1, head {h}", xlabel="Key (read from)", ylabel="Query (reader)")

    drawings = {
        "architecture.png": lambda: decoder_map(trace),
        "inside_one_head.png": lambda: head_map(trace.blocks[0].attention, 0),
        "attention_heads.png": attention_heads,
        "kv_cache.png": lambda: kv_cache_map(trained, text, "meow"),
        "training.png": lambda: training_map(history, floor),
    }
    paths = []
    for name, draw in drawings.items():
        draw()
        path = folder / name
        plt.gcf().savefig(path, dpi=110, bbox_inches="tight", facecolor="white")
        plt.close("all")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for written in save_readme_images():
        print(f"Wrote {written}")
