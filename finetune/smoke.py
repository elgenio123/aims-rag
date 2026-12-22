"""Check the adapter endpoint with grounded and insufficient-context examples."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

from train import read_messages

FALLBACK = "The information is not available in the current documents."
API = "http://127.0.0.1:11434/v1"


def api(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = Request(API + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def main():
    adapter = os.environ["ADAPTER_NAME"]
    model_ids = {model["id"].removesuffix(":latest") for model in api("/models")["data"]}
    if adapter not in model_ids:
        raise SystemExit(f"{adapter} was not registered. Loaded models: {sorted(model_ids)}")

    examples = {}
    for _, messages in read_messages(Path("/dataset/val.jsonl")):
        expects_fallback = messages[-1]["content"].strip() == FALLBACK
        examples.setdefault(expects_fallback, messages)
        if len(examples) == 2:
            break

    for messages in examples.values():
        expected = messages[-1]["content"]
        result = api("/chat/completions", {
            "model": adapter,
            "messages": messages[:-1],
            "temperature": 0,
            "max_tokens": 192,
        })
        actual = result["choices"][0]["message"]["content"]
        if not actual or not actual.strip():
            raise SystemExit("The server returned an empty answer.")
        print(f"Expected: {expected}\nActual:   {actual.strip()}\n")


if __name__ == "__main__":
    main()
