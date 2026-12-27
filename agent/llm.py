"""Thin wrapper around the Gemini API."""
import os
import time

from google import genai
from google.genai import errors, types

DEFAULT_MODEL = "gemini-2.5-flash"
_RETRY_DELAYS = (2, 8, 20, 45, 60)


class GeminiLLM:
    def __init__(self) -> None:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.model = os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        options = types.HttpOptions(timeout=90_000, base_url=os.environ.get("GEMINI_BASE_URL"))
        self.client = genai.Client(api_key=key, http_options=options)

    def generate(self, system: str, contents: list, declarations: list) -> tuple[types.Content, dict]:
        config = types.GenerateContentConfig(
            system_instruction=system,
            seed=7,  # temperature stays at the model default
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        for delay in (*_RETRY_DELAYS, None):
            try:
                response = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                break
            except errors.APIError as exc:
                if delay is None or exc.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(delay)
        candidate = (response.candidates or [None])[0]
        if candidate is None or candidate.content is None or not candidate.content.parts:
            raise RuntimeError(f"Gemini returned no content ({getattr(candidate, 'finish_reason', 'blocked')}).")
        usage = response.usage_metadata
        return candidate.content, {"prompt_tokens": getattr(usage, "prompt_token_count", None),
                                   "output_tokens": getattr(usage, "candidates_token_count", None)}
