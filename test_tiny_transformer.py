import numpy as np
import pytest

from tiny_transformer import EXAMPLES, TinyTransformer, backward, encode, next_token_loss, train


def test_kv_cache_gives_the_same_result_as_running_everything_again():
    model = TinyTransformer()
    ids = encode("the cat says meow")
    full = model.forward(ids)

    cache = model.new_cache()
    prefill = model.forward(ids[:3], cache)
    step = model.forward(ids[3:], cache)          # only the newest token goes in

    assert cache.length == 4
    assert step.logits.shape == (1, model.w_vocab.shape[1])
    np.testing.assert_allclose(prefill.logits, full.logits[:3], atol=1e-12)
    np.testing.assert_allclose(step.logits, full.logits[3:], atol=1e-12)
    for b, layer in enumerate(cache.layers):
        for h, keys in enumerate(layer.keys):
            np.testing.assert_allclose(keys, full.blocks[b].attention.heads[h].k, atol=1e-12)
            np.testing.assert_allclose(layer.values[h], full.blocks[b].attention.heads[h].v, atol=1e-12)


def test_backward_matches_finite_differences():
    model = TinyTransformer()
    ids = encode(EXAMPLES[0])
    inputs, targets = ids[:-1], ids[1:]
    grads = backward(model, model.forward(inputs), targets).weights

    def loss() -> float:
        return float(next_token_loss(model.forward(inputs), targets).mean())

    rng = np.random.default_rng(0)
    for name, weights in model.parameters().items():
        for index in rng.choice(weights.size, size=3, replace=False):
            position = np.unravel_index(index, weights.shape)
            if name == "position_embeddings" and position[0] >= len(inputs):
                continue                              # unused positions get no gradient
            saved = weights[position]
            weights[position] = saved + 1e-6
            above = loss()
            weights[position] = saved - 1e-6
            below = loss()
            weights[position] = saved
            assert grads[name][position] == pytest.approx((above - below) / 2e-6, rel=1e-4, abs=1e-8), name


def test_backward_rejects_a_kv_cache_step():
    model = TinyTransformer()
    cache = model.new_cache()
    model.forward(encode("the cat"), cache)
    with pytest.raises(ValueError):
        backward(model, model.forward(encode("says"), cache), encode("meow"))


def test_training_teaches_the_next_word():
    model = TinyTransformer()
    history = train(model, steps=200, learning_rate=0.5)

    assert history[-1] < 0.3 < history[0]
    probabilities = model.forward(encode("the cat says")).probabilities[-1]
    assert probabilities[encode("meow")[0]] > 0.9
