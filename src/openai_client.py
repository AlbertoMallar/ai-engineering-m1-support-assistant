"""Minimal OpenAI client helpers for the support CLI."""

from __future__ import annotations

from openai import OpenAI


def create_openai_client(api_key: str) -> OpenAI:
    """Create an OpenAI client with the provided API key."""
    return OpenAI(api_key=api_key)


def request_support_response(
    client: OpenAI,
    *,
    model: str,
    system_prompt: str,
    ticket: str,
) -> str:
    """Send the support ticket to OpenAI and return the raw text response."""
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": ticket},
        ],
        temperature=0.0,
        max_completion_tokens=250,
    )

    if not completion.choices:
        raise ValueError("OpenAI no devolvió ninguna respuesta.")

    content = completion.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise ValueError("OpenAI devolvió una respuesta vacía.")

    return content
