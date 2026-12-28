"""List the Gemini models your API key can use for text generation.

Model names change often, so pick one from this list (a "flash" model is the
usual free-tier choice) and put it in .env as GEMINI_MODEL.

Usage:
  python scripts/list_models.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.common.config import _load_dotenv  # noqa: E402


def main() -> None:
    _load_dotenv()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY is not set in .env")

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    names, token = [], None
    while True:
        params = {"pageSize": 100, **({"pageToken": token} if token else {})}
        resp = requests.get(url, headers={"x-goog-api-key": key}, params=params, timeout=30)
        if resp.status_code != 200:
            sys.exit(f"HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        for model in data.get("models", []):
            if "generateContent" in model.get("supportedGenerationMethods", []):
                names.append(model["name"].removeprefix("models/"))
        token = data.get("nextPageToken")
        if not token:
            break

    print("Models that support generateContent (use one as GEMINI_MODEL):")
    for name in sorted(names):
        print(f"  {name}{'   <- flash' if 'flash' in name else ''}")


if __name__ == "__main__":
    main()
