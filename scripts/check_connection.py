"""One tiny call to confirm .env credentials, base URL and model work. Prints no secrets."""
from urllib.parse import urlparse

from sql_agent.config import load_env

load_env()

import os  # noqa: E402

import anthropic  # noqa: E402

from sql_agent.agent import DEFAULT_MODEL  # noqa: E402

base = os.environ.get("ANTHROPIC_BASE_URL", "(SDK default)")
print("base host:", urlparse(base).netloc or base)
print("model:", DEFAULT_MODEL)
try:
    client = anthropic.Anthropic()
    r = client.messages.create(
        model=DEFAULT_MODEL,
        max_tokens=20,
        messages=[{"role": "user", "content": "Reply with the single word: OK"}],
    )
    text = "".join(b.text for b in r.content if b.type == "text")
    print("stop_reason:", r.stop_reason)
    print("reply:", text.strip())
    print("tokens in/out:", r.usage.input_tokens, r.usage.output_tokens)
except anthropic.APIStatusError as e:
    print(f"API error {e.status_code}: {type(e).__name__}")
    print(str(e.message)[:300])
except anthropic.APIConnectionError as e:
    print("Connection failed:", type(e).__name__, str(e)[:200])
