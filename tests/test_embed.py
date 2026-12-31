import math

import pytest

from askmydocs.embed import HashingEmbedder, make_embedder, tokenize
from askmydocs.errors import ConfigError, EmbedderUnavailable
from askmydocs.search import cosine


def test_tokenize_lowercases_drops_stopwords_and_folds_plurals():
    assert tokenize("How do I reset MY password?") == ["reset", "password"]
    assert tokenize("passwords") == ["password"]
    assert tokenize("policies") == ["policy"]
    assert tokenize("class") == ["class"]  # ends with ss: not touched
    assert tokenize("a I x 42") == ["42"]  # single letters and stopwords dropped


def test_embedder_vector_is_deterministic_and_normalized():
    emb = HashingEmbedder()
    a = emb.embed("Reset your password on the self-service portal.")
    b = emb.embed("Reset your password on the self-service portal.")
    c = emb.embed("Vacation days and sick leave policy.")
    assert a == b
    assert len(a) == emb.dim == 512
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0, abs_tol=1e-3)
    assert a != c


def test_embedder_empty_text_is_zero_vector():
    emb = HashingEmbedder()
    vector = emb.embed("the and of")
    assert vector == [0.0] * emb.dim
    assert cosine(vector, emb.embed("password")) == 0.0


def test_embedder_similar_text_scores_higher_than_unrelated():
    emb = HashingEmbedder()
    query = emb.embed("How do I reset my password?")
    related = emb.embed("Open the portal and reset a forgotten password with a new password.")
    unrelated = emb.embed("Full-time employees get 15 vacation days per year.")
    assert cosine(query, related) > cosine(query, unrelated)
    assert cosine(query, related) > 0.3


def test_embedder_bad_dim():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=8)


def test_make_embedder():
    emb = make_embedder("hashing")
    assert emb.name == "hashing-512"
    with pytest.raises(ConfigError, match="unknown embedding model"):
        make_embedder("magic")


def test_sentence_transformer_missing_or_loads():
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        with pytest.raises(EmbedderUnavailable, match="sentence-transformers"):
            make_embedder("sentence-transformers")
    else:
        pytest.skip("sentence-transformers is installed here; the missing-package path cannot be tested")
