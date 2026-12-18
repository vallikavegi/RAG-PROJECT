import re
from typing import Dict, List, Optional, Tuple


def select_model(models: List[str]) -> Tuple[Optional[str], str]:
    names = [model for model in models if isinstance(model, str)]

    qwen = [name for name in names if re.search(r"qwen", name, re.IGNORECASE)]
    if qwen:
        return qwen[0], "Qwen"

    llama = [name for name in names if re.search(r"llama", name, re.IGNORECASE)]
    if llama:
        return llama[0], "Llama"

    return None, "No compatible model"


def models_to_names(payload: Dict) -> List[str]:
    if not isinstance(payload, dict):
        return []
    return [item.get("name", "") for item in payload.get("models", []) if item.get("name")]
