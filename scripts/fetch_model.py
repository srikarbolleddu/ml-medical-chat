"""Download the embedding model (BAAI/bge-small-en-v1.5, MIT licence) at a pinned revision and
check every file's sha256. Standard library only, so the Lambda image build can run it.

    python scripts/fetch_model.py [ARTIFACT_DIR]   # skips files that are already correct
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "app" / "model_artifacts" / "embedder"
REPO = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
FILES = {
    "onnx/model.onnx": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    target_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        target = target_dir / Path(name).name
        if target.exists() and sha256(target) == expected:
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        print(f"downloading {url}")
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=300) as response, partial.open("wb") as out:  # noqa: S310 # nosec B310 - fixed https URL
            while chunk := response.read(1 << 20):
                out.write(chunk)
        if sha256(partial) != expected:
            partial.unlink()
            print(f"checksum mismatch for {name}: refusing it", file=sys.stderr)
            return 1
        partial.replace(target)
    print(f"embedder ready in {target_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
