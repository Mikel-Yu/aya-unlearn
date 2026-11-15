"""Editors: anything with .generate(messages) -> (text, usage). Swappable via config (LiteLLM model string)."""
import time


class ScriptedEditor:
    """Replays a fixed list of replies (strings). For tests and for harness smoke runs; costs nothing."""
    model = "scripted"

    def __init__(self, replies):
        self.replies, self.i = list(replies), 0

    def generate(self, messages):
        text = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return text, {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}


class LiteLLMEditor:
    """Any LiteLLM model string, e.g. `cohere_chat/c4ai-aya-expanse-32b` (COHERE_API_KEY from the environment) or
    `openai/CohereLabs/aya-expanse-8b` with api_base pointing to a local vLLM server. No tool calling is used.
    Retries with exponential backoff (trial keys are rate-limited). NOT exercised yet: needs a key / server."""

    def __init__(self, model, api_base=None, temperature=0.2, max_tokens=1024, retries=6):
        self.model, self.api_base, self.temperature, self.max_tokens, self.retries = model, api_base, temperature, max_tokens, retries

    def generate(self, messages):
        import litellm
        delay = 2.0
        for attempt in range(self.retries):
            try:
                r = litellm.completion(model=self.model, messages=messages, api_base=self.api_base,
                                       temperature=self.temperature, max_tokens=self.max_tokens)
                try:
                    cost = litellm.completion_cost(completion_response=r)
                except Exception:  # noqa: BLE001
                    cost = None
                u = r.usage
                return r.choices[0].message.content or "", {
                    "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "cost": cost}
            except Exception:  # noqa: BLE001
                if attempt == self.retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
