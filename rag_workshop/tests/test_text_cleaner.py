from core.text_cleaner import clean_text


def test_clean_text_normalizes_whitespace():
    value = "  Hello\r\n\r\n  world  \n\nThis  is   RAG.\x00"
    cleaned = clean_text(value)
    assert "\x00" not in cleaned
    assert "  " not in cleaned
    assert "Hello\n\nworld" in cleaned
