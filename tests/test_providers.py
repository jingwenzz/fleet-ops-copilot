from fleet_ops_copilot.providers import FakeEmbeddingProvider


def test_fake_embedding_deterministic():
    p = FakeEmbeddingProvider(dimension=32)
    a = p.embed_query("gateway LED amber")
    b = p.embed_query("gateway LED amber")
    assert a == b
    assert len(a) == 32


def test_fake_embedding_batch_matches_single():
    p = FakeEmbeddingProvider()
    batch = p.embed_texts(["hello world", "gateway status"])
    assert len(batch) == 2
    assert batch[0] == p.embed_query("hello world")


def test_fake_embedding_empty_text_is_zero_vector():
    p = FakeEmbeddingProvider(dimension=16)
    vec = p.embed_query("")
    assert vec == [0.0] * 16
