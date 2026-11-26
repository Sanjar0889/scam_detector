from divergence_meter.data.synthetic import generate_synthetic


def test_generation_is_reproducible_and_balanced():
    first = generate_synthetic(100, seed=17)
    second = generate_synthetic(100, seed=17)
    assert first.equals(second)
    assert len(first) == 100
    assert first["text_raw"].is_unique
    assert first["label"].value_counts().to_dict() == {"legit": 55, "scam": 45}
    assert {"latin", "cyrillic", "mixed"} & set(first["script"])
