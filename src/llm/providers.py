from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Any, Dict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import LLMConfig
from src.llm.model_registry import (
    GPT5_ALDE_MAX_COMPLETION_TOKENS,
    GPT5_REASONING_KWARGS,
    OPENROUTER_API_BASE,
    QWEN_ALDE_MAX_TOKENS,
    QWEN_ALDE_TEMPERATURE,
    is_gpt5_openai_model,
    is_qwen_openrouter_model,
    normalize_model_name,
)
from src.llm.response_payload import extract_response_payload


def _require_env(var: str) -> str:
    value = os.environ.get(var)
    if not value:
        raise ValueError(f"Required environment variable '{var}' is not set.")
    return value


def _safe_model_dump(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except (TypeError, ValueError, AttributeError):
            return str(obj)
    if hasattr(obj, "dict"):
        try:
            return obj.dict()
        except (TypeError, ValueError, AttributeError):
            return str(obj)
    return str(obj)


def build_alde_style_chat(cfg: LLMConfig) -> ChatOpenAI | ChatAnthropic:
    """Construct the same LangChain chat models as ``ALDE/src/standalone_run.py``."""
    model = cfg.model
    lower = model.lower()

    if is_qwen_openrouter_model(model):
        return ChatOpenAI(
            openai_api_key=_require_env("OPENROUTER_API_KEY"),
            openai_api_base=OPENROUTER_API_BASE,
            model_name=model,
            max_tokens=max(int(cfg.max_tokens), QWEN_ALDE_MAX_TOKENS),
            temperature=QWEN_ALDE_TEMPERATURE,
            reasoning={"max_tokens": 25000},
        )
    if "deepseek" in lower:
        # DeepSeek-R1 chain-of-thought is returned in the assistant message body; ``extract_response_payload``
        # can split it into ``reasoning_text``. Do not pass ``reasoning=...`` here: LangChain would use OpenAI's
        # Responses API, and OpenRouter responds with 400 ("Reasoning is mandatory ... cannot be disabled").
        return ChatOpenAI(
            openai_api_key=_require_env("OPENROUTER_API_KEY"),
            openai_api_base=OPENROUTER_API_BASE,
            model_name=model,
            max_tokens=max(int(cfg.max_tokens), 25000),
            temperature=cfg.temperature,
            use_responses_api=False,
        )
    if "claude" in lower or "anthropic" in lower:
        anthropic_model = model if "claude" in lower else "claude-sonnet-4-20250514"
        return ChatAnthropic(
            model=anthropic_model,
            temperature=0.6,
            max_tokens=8192,
            thinking={"type": "enabled", "budget_tokens": 25000},
        )
    if is_gpt5_openai_model(model):
        return ChatOpenAI(
            openai_api_key=_require_env("OPENAI_API_KEY"),
            model_name=model,
            max_tokens=max(int(cfg.max_tokens), GPT5_ALDE_MAX_COMPLETION_TOKENS),
            reasoning=dict(GPT5_REASONING_KWARGS),
        )
    return ChatOpenAI(
        openai_api_key=_require_env("OPENAI_API_KEY"),
        model_name=model,
        temperature=cfg.temperature,
        max_tokens=int(cfg.max_tokens),
    )


class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError

    def generate_with_details(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        return {
            "response_text": self.generate(system_prompt, user_prompt),
            "reasoning_trace": None,
            "raw_response": None,
        }


class LangChainAPILLMClient(BaseLLMClient):
    """ALDE-aligned inference: LangChain ``ChatOpenAI`` / ``ChatAnthropic`` + ``extract_response_payload``."""

    def __init__(self, cfg: LLMConfig):
        self._chat = build_alde_style_chat(cfg)

    def _invoke(self, system_prompt: str, user_prompt: str) -> Any:
        return self._chat.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        msg = self._invoke(system_prompt, user_prompt)
        payload = extract_response_payload(response=msg)
        text = (payload.get("final_text") or payload.get("combined_text") or "").strip()
        if not text and payload.get("reasoning_text"):
            text = str(payload["reasoning_text"]).strip()
        return text

    def generate_with_details(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        msg = self._invoke(system_prompt, user_prompt)
        payload = extract_response_payload(response=msg)
        response_text = (payload.get("final_text") or payload.get("combined_text") or "").strip()
        reasoning_trace = (payload.get("reasoning_text") or "").strip() or None
        if not response_text and reasoning_trace:
            response_text = reasoning_trace
        return {
            "response_text": response_text,
            "reasoning_trace": reasoning_trace,
            "raw_response": _safe_model_dump(msg),
        }


class LocalLLMClient(BaseLLMClient):
    def __init__(self, cfg: LLMConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = cfg.model
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            local_files_only=cfg.local_files_only,
            trust_remote_code=cfg.trust_remote_code,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            local_files_only=cfg.local_files_only,
            trust_remote_code=cfg.trust_remote_code,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = f"{system_prompt}\n\n{user_prompt}\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_tokens,
            do_sample=self.temperature > 0,
            temperature=max(self.temperature, 1e-4),
            top_p=0.95,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = generated[:, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()

    def generate_with_details(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        response_text = self.generate(system_prompt, user_prompt)
        return {
            "response_text": response_text,
            "reasoning_trace": None,
            "raw_response": None,
        }


def build_llm_client(cfg: LLMConfig) -> BaseLLMClient:
    cfg = replace(cfg, model=normalize_model_name(cfg.model))
    if cfg.backend == "local":
        return LocalLLMClient(cfg)
    return LangChainAPILLMClient(cfg)


def infer_provider(model_name: str) -> str:
    """Backwards compatibility: infer provider from model id."""
    lower = model_name.lower()
    if "claude" in lower:
        return "anthropic"
    if "qwen" in lower or "deepseek" in lower:
        return "openrouter"
    return "openai"
