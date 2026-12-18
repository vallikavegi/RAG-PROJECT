from core.model_selector import select_model


def test_qwen_priority():
    model, family = select_model(["llama3.2:1b", "qwen2.5:1.5b"])
    assert model == "qwen2.5:1.5b"
    assert family == "Qwen"


def test_llama_fallback():
    model, family = select_model(["llama3.1:8b"])
    assert model == "llama3.1:8b"
    assert family == "Llama"


def test_no_model():
    model, family = select_model(["nomic-embed-text"])
    assert model is None
    assert family == "No compatible model"
