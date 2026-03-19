from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict

from src.config import LLMConfig


def infer_provider(model_name: str) -> str:
    """Return 'anthropic', 'lambda', or 'openai' based on model name."""
    lower = model_name.lower()
    if "claude" in lower:
        return "anthropic"
    if "qwen" in lower or "deepseek" in lower:
        return "lambda"
    return "openai"


def _require_env(var: str) -> str:
    value = os.environ.get(var)
    if not value:
        raise ValueError(f"Required environment variable '{var}' is not set.")
    return value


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


class OpenAILLMClient(BaseLLMClient):
    def __init__(self, cfg: LLMConfig):
        from openai import OpenAI
        self.client = OpenAI(api_key=_require_env("OPENAI_API_KEY"))
        self.model = cfg.model
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        # Newer GPT-5 models use max_completion_tokens in Chat Completions.
        if self.model.lower().startswith("gpt-5"):
            payload["max_completion_tokens"] = self.max_tokens
        else:
            payload["max_tokens"] = self.max_tokens
        response = self.client.chat.completions.create(**payload)
        return response.choices[0].message.content or ""

    def generate_with_details(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        if self.model.lower().startswith("gpt-5"):
            payload["max_completion_tokens"] = self.max_tokens
        else:
            payload["max_tokens"] = self.max_tokens

        response = self.client.chat.completions.create(**payload)
        message = response.choices[0].message if response.choices else None
        response_text = message.content if message and message.content else ""
        reasoning_trace = None
        if message is not None:
            reasoning_trace = getattr(message, "reasoning", None)
            if reasoning_trace is None:
                reasoning_trace = getattr(message, "reasoning_content", None)
        return {
            "response_text": response_text,
            "reasoning_trace": reasoning_trace,
            "raw_response": _safe_model_dump(response),
        }


class LambdaLLMClient(BaseLLMClient):
    """Lambda Labs hosted models (Qwen, DeepSeek, etc.) via OpenAI-compatible API."""

    def __init__(self, cfg: LLMConfig):
        from openai import OpenAI
        self.client = OpenAI(
            api_key=_require_env("LAMBDA_API_KEY"),
            base_url="https://api.lambda.ai/v1",
        )
        self.model = cfg.model
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""

    def generate_with_details(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        message = response.choices[0].message if response.choices else None
        response_text = message.content if message and message.content else ""
        reasoning_trace = None
        if message is not None:
            reasoning_trace = getattr(message, "reasoning", None)
            if reasoning_trace is None:
                reasoning_trace = getattr(message, "reasoning_content", None)
        return {
            "response_text": response_text,
            "reasoning_trace": reasoning_trace,
            "raw_response": _safe_model_dump(response),
        }


class AnthropicLLMClient(BaseLLMClient):
    def __init__(self, cfg: LLMConfig):
        import anthropic
        self.client = anthropic.Anthropic(api_key=_require_env("ANTHROPIC_API_KEY"))
        self.model = cfg.model
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return message.content[0].text if message.content else ""

    def generate_with_details(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        content_blocks = message.content or []
        text_parts = [getattr(block, "text", "") for block in content_blocks if getattr(block, "text", "")]
        reasoning_parts = []
        for block in content_blocks:
            if getattr(block, "type", "") == "thinking":
                thinking = getattr(block, "thinking", None)
                if thinking:
                    reasoning_parts.append(thinking)
        return {
            "response_text": "\n".join(text_parts).strip(),
            "reasoning_trace": "\n".join(reasoning_parts).strip() if reasoning_parts else None,
            "raw_response": _safe_model_dump(message),
        }


class LocalLLMClient(BaseLLMClient):
    def __init__(self, cfg: LLMConfig):
        # Import heavy local-model dependencies lazily so API backend does not
        # require a functional torch/transformers install.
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
    if cfg.backend == "local":
        return LocalLLMClient(cfg)
    provider = infer_provider(cfg.model)
    if provider == "anthropic":
        return AnthropicLLMClient(cfg)
    if provider == "lambda":
        return LambdaLLMClient(cfg)
    return OpenAILLMClient(cfg)
