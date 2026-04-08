"""Mirror ALDE ``hypothesis_utils.extract_response_payload`` for LangChain AIMessages (no numpy/pandas)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

try:
    from langchain_core.messages import BaseMessage
except Exception:  # pragma: no cover
    BaseMessage = None  # noqa: F841


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            return json_safe(value.item())
        except Exception:
            pass
    return str(value)


def extract_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and item.get("text"):
                    chunks.append(str(item["text"]))
                elif "text" in item:
                    chunks.append(str(item["text"]))
                else:
                    chunks.append(json.dumps(json_safe(item), ensure_ascii=True))
            else:
                chunks.append(str(item))
        return "\n".join(chunks)
    if isinstance(content, dict):
        if "text" in content:
            return str(content["text"])
        return json.dumps(json_safe(content), ensure_ascii=True)
    return str(content)


def _content_item_to_dict(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return json_safe(item)
    if hasattr(item, "model_dump") and callable(item.model_dump):
        try:
            return json_safe(item.model_dump())
        except Exception:
            pass
    data: Dict[str, Any] = {}
    for attr in (
        "type",
        "text",
        "thinking",
        "summary",
        "content",
        "signature",
        "annotations",
        "logprobs",
        "citations",
        "extras",
    ):
        if hasattr(item, attr):
            data[attr] = json_safe(getattr(item, attr))
    if data:
        return data
    return {"type": item.__class__.__name__, "text": str(item)}


def normalize_content_blocks(content: Any) -> List[Dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, list):
        return [_content_item_to_dict(item) for item in content]
    if isinstance(content, dict):
        return [json_safe(content)]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [_content_item_to_dict(content)]


def _extract_reasoning_from_summary(summary: Any) -> str:
    if isinstance(summary, list):
        parts: List[str] = []
        for item in summary:
            if isinstance(item, dict):
                if item.get("type") == "summary_text" and item.get("text"):
                    parts.append(str(item["text"]))
                elif item.get("text"):
                    parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    if isinstance(summary, str):
        return summary.strip()
    return ""


def _reasoning_texts_from_details(details: Any) -> List[str]:
    if details is None:
        return []
    if isinstance(details, str):
        s = details.strip()
        return [s] if s else []
    if not isinstance(details, list):
        return []
    out: List[str] = []
    for item in details:
        if not isinstance(item, dict):
            continue
        t = str(item.get("type", "")).lower()
        if t in ("reasoning.text", "reasoning_text") or t.endswith(".text"):
            tx = item.get("text")
            if isinstance(tx, str) and tx.strip():
                out.append(tx.strip())
        elif t in ("reasoning.summary", "reasoning_summary") or t.endswith(".summary"):
            sm = item.get("summary")
            if isinstance(sm, str) and sm.strip():
                out.append(sm.strip())
            elif sm is not None:
                extracted = _extract_reasoning_from_summary(sm)
                if extracted:
                    out.append(extracted)
    return out


def _message_openrouter_reasoning_parts(response: Any) -> List[str]:
    parts: List[str] = []
    if response is None:
        return parts
    for attr in ("reasoning", "reasoning_content"):
        val = getattr(response, attr, None)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    parts.extend(_reasoning_texts_from_details(getattr(response, "reasoning_details", None)))
    for carrier in (getattr(response, "additional_kwargs", None), getattr(response, "response_metadata", None)):
        if not isinstance(carrier, dict):
            continue
        for key in ("reasoning", "reasoning_content"):
            val = carrier.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        parts.extend(_reasoning_texts_from_details(carrier.get("reasoning_details")))
    return parts


def _dedupe_preserve_order(parts: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for p in parts:
        s = str(p).strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def split_think_tags(text: str) -> Dict[str, str]:
    """
    Strip chain-of-thought wrappers some providers embed in the assistant *string* content.

    DeepSeek-R1 often documents CoT inside backtick-delimited think segments (Together/OpenRouter-style).
    """
    if not isinstance(text, str):
        return {"reasoning_text": "", "final_text": ""}
    s = text
    reasoning_parts: List[str] = []
    bt = chr(96)  # backtick
    strip_patterns = [
        re.compile(bt + bt + r"(.*?)" + bt + bt, re.DOTALL | re.IGNORECASE),
        re.compile(bt + "think" + bt + r"(.*?)" + bt + "think" + bt, re.DOTALL | re.IGNORECASE),
        re.compile(r"<redacted_thinking>(.*?)</redacted_thinking>", re.DOTALL | re.IGNORECASE),
    ]
    for rx in strip_patterns:
        for m in rx.findall(s):
            chunk = (m or "").strip()
            if chunk:
                reasoning_parts.append(chunk)
        s = rx.sub("", s)
    return {
        "reasoning_text": "\n\n".join(reasoning_parts).strip(),
        "final_text": s.strip(),
    }


def extract_response_payload(response: Any = None, content: Any = None) -> Dict[str, Any]:
    if content is None and response is not None:
        content = getattr(response, "content", None)

    tagged_content = (
        split_think_tags(content)
        if isinstance(content, str)
        else {"reasoning_text": "", "final_text": ""}
    )
    blocks = normalize_content_blocks(content)
    reasoning_parts: List[str] = []
    final_parts: List[str] = []

    for block in blocks:
        block_type = str(block.get("type", "")).lower()
        if block_type == "reasoning":
            reasoning = _extract_reasoning_from_summary(block.get("summary"))
            if reasoning:
                reasoning_parts.append(reasoning)
        elif block_type.startswith("reasoning."):
            if block.get("text"):
                reasoning_parts.append(str(block["text"]).strip())
            reasoning = _extract_reasoning_from_summary(block.get("summary"))
            if reasoning:
                reasoning_parts.append(reasoning)
        elif block_type in {"thinking", "redacted_thinking"}:
            if block.get("thinking"):
                reasoning_parts.append(str(block["thinking"]).strip())
        elif block_type in {"text", "output_text"}:
            if block.get("text"):
                final_parts.append(str(block["text"]).strip())
        elif block_type == "message" and isinstance(block.get("content"), list):
            nested = extract_response_payload(content=block.get("content"))
            if nested["reasoning_text"]:
                reasoning_parts.append(nested["reasoning_text"])
            if nested["final_text"]:
                final_parts.append(nested["final_text"])

    reasoning_parts.extend(_message_openrouter_reasoning_parts(response))

    additional_kwargs = json_safe(getattr(response, "additional_kwargs", {})) if response is not None else {}
    response_metadata = json_safe(getattr(response, "response_metadata", {})) if response is not None else {}

    for carrier in (additional_kwargs, response_metadata):
        if isinstance(carrier, dict):
            if carrier.get("reasoning_content"):
                reasoning_parts.append(str(carrier["reasoning_content"]).strip())
            if carrier.get("reasoning"):
                reasoning_parts.append(str(carrier["reasoning"]).strip())
            if carrier.get("thinking"):
                reasoning_parts.append(str(carrier["thinking"]).strip())
            if carrier.get("content") and not blocks:
                nested = extract_response_payload(content=carrier.get("content"))
                if nested["reasoning_text"]:
                    reasoning_parts.append(nested["reasoning_text"])
                if nested["final_text"]:
                    final_parts.append(nested["final_text"])

    combined_text = extract_text(content)
    if isinstance(content, str):
        if tagged_content["reasoning_text"]:
            reasoning_parts.append(tagged_content["reasoning_text"])
        if tagged_content["final_text"] and tagged_content["final_text"] != content.strip():
            final_parts = [tagged_content["final_text"]]

    reasoning_text = "\n\n".join(_dedupe_preserve_order(reasoning_parts)).strip()
    final_text = "\n\n".join(part for part in final_parts if part).strip()
    if not final_text and combined_text:
        final_text = tagged_content["final_text"] or combined_text
        if tagged_content["reasoning_text"] and not reasoning_text:
            reasoning_text = tagged_content["reasoning_text"]

    return {
        "reasoning_text": reasoning_text,
        "final_text": final_text,
        "combined_text": combined_text,
        "content_blocks": blocks,
        "additional_kwargs": additional_kwargs,
        "response_metadata": response_metadata,
    }
