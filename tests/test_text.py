from divergence_meter.data.text import baseline_normalize, detect_script


def test_baseline_normalize_masks_and_preserves_words():
    result = baseline_normalize("  KARTA’NI https://bad.test  +998 90 123 45 67  ")
    assert result == "karta'ni <url> <num>"


def test_script_detection():
    assert detect_script("salom dunyo") == "latin"
    assert detect_script("салом дунё") == "cyrillic"
    assert detect_script("salom дунё") == "mixed"
