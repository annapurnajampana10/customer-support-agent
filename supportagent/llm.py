"""LLM interface plus three implementations: Extractive (no LLM), Scripted (tests), Gemini (real)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from . import config
from .retriever import tokenize


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str = ""


@dataclass
class Message:
    role: str                       # user | assistant | tool
    content: str = ""
    tool_calls: list = field(default_factory=list)
    tool_name: str = ""             # for role == tool
    raw: Any = None                 # provider object (Gemini needs it back to keep thought signatures)


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    raw: Any = None


class LLM(Protocol):
    def generate(self, system: str, messages: list, tools: list) -> LLMResponse: ...


NO_INFO = "I don't have that information. I can create a support ticket so a human agent can help."


class ExtractiveLLM:
    """Baseline with no LLM: returns the best-matching sentences from the retrieved context."""

    def generate(self, system, messages, tools):
        last = next(m for m in reversed(messages) if m.role == "user").content
        m = re.search(r"CONTEXT:\n(.*)\nQUESTION: (.*)", last, re.S)
        if not m or "NO_CONTEXT" in m.group(1)[:20]:
            return LLMResponse(text=NO_INFO)
        q = set(tokenize(m.group(2)))
        blocks = re.findall(r"^\[(\S+#\d+)\] (.*?)(?=^\[\S+#\d+\] |\Z)", m.group(1), re.S | re.M)
        if not blocks:
            return LLMResponse(text=NO_INFO)
        cands = []
        for cid, body in blocks:  # best sentences across ALL retrieved chunks
            for line in body.split("\n")[1:]:
                line = line.strip().lstrip("- ").strip()
                for s in re.split(r"(?<=[.!?])\s+", line):
                    if s:
                        cands.append((len(q & set(tokenize(s))), -len(s), s, cid))
        cands.sort(reverse=True)
        top = cands[:2]
        return LLMResponse(text=" ".join(c[2] for c in top) + " " + " ".join(f"[{c}]" for c in dict.fromkeys(t[3] for t in top)))


class ScriptedLLM:
    """Plays back canned responses (or calls a function); records what it was sent."""

    def __init__(self, script):
        self.script = script
        self.calls = []

    def generate(self, system, messages, tools):
        self.calls.append({"system": system, "messages": list(messages), "tools": tools})
        if callable(self.script):
            return self.script(system, messages, tools)
        return self.script.pop(0)


class GeminiLLM:
    """Gemini via google-genai. NOTE: written against the SDK docs; not run in the dev sandbox (no key/network)."""

    def __init__(self, model: str = None, api_key: str = None, max_retries: int = 3, sleep: Callable = time.sleep):
        from google import genai  # lazy: only needed in gemini mode
        from google.genai import types
        import os
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY in your .env file (get a free key at https://aistudio.google.com).")
        self.genai, self.types = genai, types
        self.client = genai.Client(api_key=key)
        self.model = model or config.GEMINI_MODEL
        self.max_retries, self.sleep = max_retries, sleep

    def _tools(self, specs):
        t = self.types
        decls = [t.FunctionDeclaration(name=s["name"], description=s["description"],
                                       parameters=t.Schema(type="OBJECT",
                                                           properties={k: t.Schema(**v) for k, v in s["properties"].items()},
                                                           required=s["required"])) for s in specs]
        return [t.Tool(function_declarations=decls)]

    def _contents(self, messages):
        t = self.types
        out, pending = [], []
        def flush():
            nonlocal pending
            if pending:
                out.append(t.Content(role="user", parts=pending)); pending = []
        for m in messages:
            if m.role == "tool":
                pending.append(t.Part.from_function_response(name=m.tool_name, response={"result": m.content}))
                continue
            flush()
            if m.role == "user":
                out.append(t.Content(role="user", parts=[t.Part(text=m.content)]))
            else:  # assistant: reuse the provider's own object when we have it (keeps thought signatures)
                out.append(m.raw if m.raw is not None else t.Content(role="model", parts=[t.Part(text=m.content)]))
        flush()
        return out

    def generate(self, system, messages, tools):
        t = self.types
        cfg = t.GenerateContentConfig(system_instruction=system, tools=self._tools(tools) if tools else None,
                                      automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
                                      temperature=0.2)
        for attempt in range(self.max_retries + 1):
            try:
                r = self.client.models.generate_content(model=self.model, contents=self._contents(messages), config=cfg)
                break
            except Exception as e:  # retry only transient errors
                code = getattr(e, "code", None)
                if code in (429, 500, 503) and attempt < self.max_retries:
                    self.sleep(2 ** attempt * 2); continue
                raise
        cand = r.candidates[0] if r.candidates else None
        parts = (cand.content.parts or []) if cand and cand.content else []
        calls = [ToolCall(p.function_call.name, dict(p.function_call.args or {})) for p in parts if p.function_call]
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        u = getattr(r, "usage_metadata", None)
        usage = {"input_tokens": getattr(u, "prompt_token_count", 0) or 0, "output_tokens": getattr(u, "candidates_token_count", 0) or 0}
        return LLMResponse(text=text, tool_calls=calls, usage=usage, raw=cand.content if cand else None)
