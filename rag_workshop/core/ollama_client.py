from typing import Dict, List

import requests


OLLAMA_URL = "http://localhost:11434"


def detect_ollama_models(timeout: int = 3) -> Dict:
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        names = [item.get("name", "") for item in payload.get("models", []) if item.get("name")]
        return {"connected": True, "models": names, "error": None}
    except requests.exceptions.ConnectionError:
        return {"connected": False, "models": [], "error": "Ollama is not running on localhost:11434."}
    except requests.exceptions.Timeout:
        return {"connected": False, "models": [], "error": "Ollama did not respond in time."}
    except Exception as exc:
        return {"connected": False, "models": [], "error": str(exc)}


def generate_answer(model: str, system_prompt: str, user_prompt: str,
                   temperature: float = 0.2, timeout: int = 120) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }

    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    message = data.get("message", {})
    return (message.get("content") or "").strip()
