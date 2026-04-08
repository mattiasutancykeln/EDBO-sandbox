"""
Canonical model IDs aligned with ALDE `src/standalone_run.py` and mols selectors
(`LLMFeaturiseQwenSelector`, `LLMFatSelector` / `LLMFeaturiseSmartSelector`).
"""

from __future__ import annotations

# OpenRouter (OpenAI-compatible Chat Completions; ``OPENROUTER_API_KEY``)
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
MODEL_QWEN3_32B_OPENROUTER = "qwen/qwen3-32b"
MODEL_DEEPSEEK_R1_0528_OPENROUTER = "deepseek/deepseek-r1-0528"
# OpenAI (ALDE / mols OpenAIAPI default): pinned snapshot; `gpt-5` is an API alias of this id.
MODEL_GPT5 = "gpt-5-2025-08-07"

# ALDE standalone: qwen temp 0.6, max_tokens 25000 (thinking LLM)
QWEN_ALDE_TEMPERATURE = 0.6
QWEN_ALDE_MAX_TOKENS = 25000

# ALDE GPT-5 path
GPT5_ALDE_MAX_COMPLETION_TOKENS = 25000

# ALDE ``ChatOpenAI(..., reasoning=...)`` and EDBO (identical LangChain stack).
GPT5_REASONING_KWARGS = {"effort": "medium", "summary": "detailed"}


def normalize_model_name(name: str) -> str:
    """Map CLI shortcuts to OpenRouter / OpenAI model ids."""
    key = name.strip().lower()
    aliases = {
        "qwen": MODEL_QWEN3_32B_OPENROUTER,
        "qwen3": MODEL_QWEN3_32B_OPENROUTER,
        "qwen3-32b": MODEL_QWEN3_32B_OPENROUTER,
        "qwen3-32b-fp8": MODEL_QWEN3_32B_OPENROUTER,
        "qwen3-30b-a3b": MODEL_QWEN3_32B_OPENROUTER,
        "qwen/qwen3-30b-a3b": MODEL_QWEN3_32B_OPENROUTER,
        "qwen/qwen3-32b": MODEL_QWEN3_32B_OPENROUTER,
        "deepseek": MODEL_DEEPSEEK_R1_0528_OPENROUTER,
        "deepseek-r1": MODEL_DEEPSEEK_R1_0528_OPENROUTER,
        "deepseek-r1-0528": MODEL_DEEPSEEK_R1_0528_OPENROUTER,
        "deepseek/deepseek-r1-0528": MODEL_DEEPSEEK_R1_0528_OPENROUTER,
        "gpt": MODEL_GPT5,
        "gpt5": MODEL_GPT5,
        "gpt-5": MODEL_GPT5,
    }
    return aliases.get(key, name.strip())


def is_qwen_openrouter_model(model_name: str) -> bool:
    return "qwen" in model_name.lower()


def is_gpt5_openai_model(model_name: str) -> bool:
    return model_name.lower().startswith("gpt-5")
