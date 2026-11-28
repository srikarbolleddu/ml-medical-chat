# ml-medical-chat

Retrieval-augmented health information assistant over MedlinePlus health topic summaries (public
domain, NLM), served as a public demo API plus a standalone demo UI in `web/`. Rebuilt from a UT
Austin PGP-AIML project (medical RAG) on public-domain text -- never commit course data (the Merck
Manual) or notebooks.

## Layout
- `app/corpus.py` -- XML parsing (defusedxml), cleaning, paragraph chunking.
- `app/retrieval.py` -- bge-small ONNX embedder + NumPy index (`model_artifacts/index.npy`, `chunks.json`).
- `app/safety.py` -- emergency / self-harm checks that run before any model call.
- `app/llm.py` -- Groq chat completion; key from SSM (`GROQ_API_KEY_PARAMETER`) or `GROQ_API_KEY` locally.
- `app/assistant.py` -- safety -> retrieve -> answer, with sources-only fallback and a daily cap.
- `training/build_index.py` -- downloads MedlinePlus, snapshots `data/topics.jsonl`, builds + evaluates the index.
- `eval/questions.json` -- 50 hand-written questions; keep them hand-written (never generated from the corpus).

## Commands
- `uv sync` · `uv run python scripts/fetch_model.py` · `uv run python training/build_index.py` · `uv run fastapi dev app/main.py`
- Checks: `uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run coverage run -m pytest && uv run coverage report && uv run bandit -q -r app training && uv run pip-audit --skip-editable`

## Rules
- Numbers quoted anywhere (README, portfolio, blog) come from `reports/metrics.json` only.
- Never read, print or commit the Groq key. Tests must never call Groq or AWS (see `tests/conftest.py`).
- Answers render as plain text; keep the disclaimer and the safety checks.
- Infra changes go through the `terraform-aws-deploy` skill and `infra-reviewer` before `apply`.
