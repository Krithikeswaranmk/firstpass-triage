"""Say which keys are missing or refused, without printing them. Listing models costs no model quota."""
import os
import sys

import httpx

CHECKS = {
    "GROQ_API_KEY": ("https://api.groq.com/openai/v1/models", "Authorization", "Bearer {}"),
    "GEMINI_API_KEY": ("https://generativelanguage.googleapis.com/v1beta/models", "x-goog-api-key", "{}"),
    "HF_TOKEN": ("https://huggingface.co/api/whoami-v2", "Authorization", "Bearer {}"),
}


def main() -> int:
    bad = []
    for name, (url, header, form) in CHECKS.items():
        key = os.environ.get(name, "")
        if not key:
            state = "missing"
        else:
            try:
                code = httpx.get(url, headers={header: form.format(key.strip())}, timeout=20).status_code
                state = "works" if code == 200 else f"refused (HTTP {code})"
            except (httpx.HTTPError, ValueError) as e:
                state = f"could not be checked ({type(e).__name__})"
        print(f"{name}: {state}")
        if state != "works":
            bad.append(name)
    return 1 if "GROQ_API_KEY" in bad else 0  # the tests only need Groq


if __name__ == "__main__":
    sys.exit(main())
