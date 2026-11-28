"""Record the API's responses into web/src/fixture.json.

The standalone demo page falls back to these when it isn't connected to a live API, so it always
shows something real. Run with GROQ_API_KEY set to record full answers; without it, the replies
are the "sources only" responses. Re-run after rebuilding the index.
"""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

OUT = Path(__file__).resolve().parents[1] / "web" / "src" / "fixture.json"


def main() -> None:
    client = TestClient(app)
    samples = client.get("/api/v1/samples").json()
    fixture = {
        "schema": client.get("/api/v1/schema").json(),
        "samples": samples,
        "explore": client.get("/api/v1/explore").json(),
        "replies": [
            client.post("/api/v1/chat", json={"question": s["inputs"]["question"]}).json()
            for s in samples
        ],
    }
    OUT.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n")
    modes = {r["mode"] for r in fixture["replies"]}
    print(f"wrote {OUT} (reply modes: {', '.join(sorted(modes))})")


if __name__ == "__main__":
    main()
