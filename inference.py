"""Standalone inference client for Store-1-Search via Ollama OpenAI-compatible API."""

import os
from openai import OpenAI

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Softsasi/store-1-search")
SYSTEM_PROMPT = 'You are Softsasi Store AI Search, an ultra-fast multilingual (English, Bangla, Banglish) intent analyzer and semantic app matcher for Softsasi Store. Output ONLY raw valid JSON (no markdown fences, no <think> tags, no prose).'


def predict(prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    sample = 'Expand this Softsasi Store user search query into structured search filters across Apps, Games, Websites, Assets, Themes, Plugins.\nQuery: "dark mode bangla news reading app"\nReturn ONLY raw JSON with keys categories, subcategories, keywords.'
    print(predict(sample))
