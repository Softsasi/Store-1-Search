"""Smoke & schema evaluation script for Store-1-Search."""

import json
import sys
from inference import predict

SAMPLE_PROMPT = 'Expand this Softsasi Store user search query into structured search filters across Apps, Games, Websites, Assets, Themes, Plugins.\nQuery: "dark mode bangla news reading app"\nReturn ONLY raw JSON with keys categories, subcategories, keywords.'
JSON_MODE = True


def main():
    output = predict(SAMPLE_PROMPT).strip()
    print("Output:", output)
    assert len(output) > 0, "Empty model output"
    assert "<think>" not in output, "Unexpected <think> tag in output"
    if JSON_MODE:
        parsed = json.loads(output)
        print("Valid JSON parsed:", type(parsed).__name__)
    print("PASS: Store-1-Search evaluation succeeded.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
