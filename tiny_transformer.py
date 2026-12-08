"""A small, inspectable transformer. Arrays hold one sequence, one row per token."""

from dataclasses import dataclass

import numpy as np


VOCAB = ("the", "cat", "dog", "duck", "says", "meow", "woof", "quack", "<bos>", "<eos>")
TOKEN_TO_ID = {word: i for i, word in enumerate(VOCAB)}


def encode(text: str) -> np.ndarray:
    words = text.lower().split()
    if not words:
        raise ValueError("Enter at least one word.")
    for word in words:
        if word not in TOKEN_TO_ID:
            raise ValueError(f"Unknown token {word!r}. Choose from: {', '.join(VOCAB)}")
    return np.array([TOKEN_TO_ID[word] for word in words])


def decode(ids: np.ndarray) -> str:
    return " ".join(VOCAB[i] for i in ids)


def softmax(x: np.ndarray) -> np.ndarray:
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def layer_norm(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)


def causal_mask(length: int) -> np.ndarray:
    """True means the query (row) may read the key (column), including itself."""
    return np.tri(length, dtype=bool)


@dataclass
class HeadTrace:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    scores: np.ndarray
    masked_scores: np.ndarray
    weights: np.ndarray
    context: np.ndarray


def scaled_dot_product_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, allowed: np.ndarray | None = None
) -> HeadTrace:
    scores = (q @ k.T) / np.sqrt(q.shape[-1])
    masked_scores = scores
    if allowed is not None:
        if allowed.shape != scores.shape or allowed.dtype != np.bool_:
            raise ValueError("Use a boolean mask with one row per query and one column per key.")
        if not allowed.any(axis=1).all():
            raise ValueError("Each query needs at least one visible key.")
        masked_scores = np.where(allowed, scores, -np.inf)
    weights = softmax(masked_scores)
    context = weights @ v
    return HeadTrace(q, k, v, scores, masked_scores, weights, context)


@dataclass
class AttentionTrace:
    heads: list[HeadTrace]
    joined: np.ndarray
    output: np.ndarray


class MultiHeadAttention:
    def __init__(self, width: int, n_heads: int, rng: np.random.Generator) -> None:
        if width < 1 or n_heads < 1 or width % n_heads:
            raise ValueError("Choose a positive width divisible by the number of heads.")
        shape = (n_heads, width, width // n_heads)
        scale = 1 / np.sqrt(width)
        self.w_q = rng.normal(0, scale, shape)
        self.w_k = rng.normal(0, scale, shape)
        self.w_v = rng.normal(0, scale, shape)
        self.w_o = rng.normal(0, scale, (width, width))

    def forward(
        self, query_states: np.ndarray, memory: np.ndarray, allowed: np.ndarray | None = None
    ) -> AttentionTrace:
        heads = []
        for h in range(len(self.w_q)):
            q = query_states @ self.w_q[h]
            k = memory @ self.w_k[h]
            v = memory @ self.w_v[h]
            heads.append(scaled_dot_product_attention(q, k, v, allowed))
        joined = np.concatenate([head.context for head in heads], axis=-1)
        output = joined @ self.w_o
        return AttentionTrace(heads, joined, output)


@dataclass
class BlockTrace:
    normalized: np.ndarray
    attention: AttentionTrace
    after_attention: np.ndarray
    ff_input: np.ndarray
    ff_hidden: np.ndarray
    ff_output: np.ndarray
    output: np.ndarray


class TransformerBlock:
    def __init__(self, width: int, n_heads: int, ff_width: int, rng: np.random.Generator) -> None:
        self.attention = MultiHeadAttention(width, n_heads, rng)
        self.w_in = rng.normal(0, 1 / np.sqrt(width), (width, ff_width))
        self.w_out = rng.normal(0, 1 / np.sqrt(ff_width), (ff_width, width))

    def feed_forward(self, normalized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.maximum(0, normalized @ self.w_in)
        return hidden, hidden @ self.w_out

    def forward(self, x: np.ndarray, allowed: np.ndarray | None = None) -> BlockTrace:
        normalized = layer_norm(x)
        attention = self.attention.forward(normalized, normalized, allowed)
        after_attention = x + attention.output
        ff_input = layer_norm(after_attention)
        ff_hidden, ff_output = self.feed_forward(ff_input)
        output = after_attention + ff_output
        return BlockTrace(normalized, attention, after_attention, ff_input, ff_hidden, ff_output, output)


@dataclass
class ForwardTrace:
    token_vectors: np.ndarray
    position_vectors: np.ndarray
    embeddings: np.ndarray
    allowed: np.ndarray
    blocks: list[BlockTrace]
    hidden: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray


class TinyTransformer:
    """A pre-norm, decoder-only language model; forward keeps intermediates for inspection."""

    def __init__(
        self, *, width: int = 8, n_heads: int = 2, ff_width: int = 16,
        n_layers: int = 2, max_length: int = 16, seed: int = 7
    ) -> None:
        if min(width, n_heads, ff_width, n_layers, max_length) < 1:
            raise ValueError("All model dimensions must be positive.")
        rng = np.random.default_rng(seed)
        self.token_embeddings = rng.normal(0, 0.7, (len(VOCAB), width))
        self.position_embeddings = rng.normal(0, 0.2, (max_length, width))
        self.blocks = [TransformerBlock(width, n_heads, ff_width, rng) for _ in range(n_layers)]
        self.w_vocab = rng.normal(0, 1 / np.sqrt(width), (width, len(VOCAB)))

    def embed(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(ids)
        if ids.ndim != 1 or not 1 <= ids.size <= len(self.position_embeddings):
            raise ValueError(f"Supply one sequence of 1 to {len(self.position_embeddings)} token IDs.")
        if not np.issubdtype(ids.dtype, np.integer) or (ids < 0).any() or (ids >= len(VOCAB)).any():
            raise ValueError(f"Token IDs must be integers from 0 to {len(VOCAB) - 1}.")
        return self.token_embeddings[ids], self.position_embeddings[:len(ids)]

    def forward(self, ids: np.ndarray) -> ForwardTrace:
        token_vectors, position_vectors = self.embed(ids)
        embeddings = token_vectors + position_vectors
        allowed = causal_mask(len(embeddings))
        x = embeddings
        blocks = []
        for block in self.blocks:
            result = block.forward(x, allowed)
            blocks.append(result)
            x = result.output
        hidden = layer_norm(x)
        logits = hidden @ self.w_vocab
        probabilities = softmax(logits)
        return ForwardTrace(token_vectors, position_vectors, embeddings, allowed, blocks,
                            hidden, logits, probabilities)
