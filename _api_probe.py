"""Temporary connectivity probe for the configured chat endpoint."""

from __future__ import annotations

import os
import pathlib

from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parent
for raw in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    key, value = line.split("=", 1)
    if key.strip() not in os.environ:
        os.environ[key.strip()] = value.strip().strip('"').strip("'")

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    api_key=os.environ["DEEPSEEK_API_KEY"],
)
resp = client.chat.completions.create(
    model=os.getenv("LLM_MODEL", "deepseek-flash"),
    messages=[{"role": "user", "content": "Reply with exactly: OK"}],
    temperature=0.2,
    max_tokens=16,
)
print("endpoint reachable. model reply:", repr(resp.choices[0].message.content))
