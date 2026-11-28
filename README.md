# Health Information Assistant (RAG)

Ask a health question and get a short answer **built only from MedlinePlus**, the U.S. National
Library of Medicine's consumer health encyclopedia, with a numbered link to every passage used. A
retrieval step finds the passages; a language model on Groq writes the answer from them; if nothing
relevant is found, it says so instead of guessing.

- **Live demo:** [srikarbolleddu.github.io/ml-medical-chat](https://srikarbolleddu.github.io/ml-medical-chat/)
  (standalone, from `web/`), also embedded in the
  [case study on srikarbolleddu.com](https://srikarbolleddu.com/projects/ai-powered-chat-application)
- **Stack:** bge-small-en-v1.5 embeddings (ONNX Runtime) · NumPy vector search · Groq
  (`openai/gpt-oss-20b`) · FastAPI · AWS Lambda (container) · API Gateway · React (Vite)

> Project from the UT Austin Post-Graduate Program in AI & Machine Learning, rebuilt from scratch on
> public-domain health information. The course's notebooks and data (a copyrighted medical manual)
> are not used or included.

> **Not medical advice.** This is a demo of a technique. Answers can be wrong or incomplete; for your
> own situation, talk to a doctor or pharmacist. In an emergency, call 911.

## Results: does retrieval find the right passage?

An assistant can only be as good as the passages it is handed, so retrieval is measured on its own.
[`eval/questions.json`](eval/questions.json) has 50 questions **written by hand in everyday words**
("Why does it burn when I pee?"), each paired with the MedlinePlus topics that answer it. They were
not generated from the corpus, so they don't share its wording.

| Retrieval (on 1,011 topics) | Right topic first | Right topic in top 4 | MRR |
|---|---|---|---|
| **Embeddings, 900-char passages** | **74%** | **98%** | **0.85** |
| Embeddings, 400-char passages | 64% | 96% | 0.77 |
| Embeddings, 2,000-char passages | 72% | 90% | 0.81 |
| Keywords (BM25), 900-char passages | 44% | 78% | 0.60 |

All numbers come from [`reports/metrics.json`](reports/metrics.json), which
`training/build_index.py` writes.

- **Embeddings beat keywords by 20 points** at top 4. They match meaning, not words: for "Why does it
  burn when I pee?" they find *Urinary Tract Infections*, while keyword search returns *Gout* and
  *Eye Care*.
- **Passage size matters.** Small passages lose context ("it", "this condition"); large ones dilute
  the match. About 900 characters (a few paragraphs, each prefixed with the topic's title) did best.
- **One question still misses** in the top 4, listed in the report and the demo's Explore panel:
  "thick silvery scales on the elbows and knees" retrieves *Psoriatic Arthritis* and *Elbow
  Injuries*, but not *Psoriasis*.

## How a question is answered

1. **Safety check first.** Questions that suggest an emergency or self-harm get a fixed message
   (911, 988, Poison Control) without calling any model.
2. **Retrieve.** The question is embedded with bge-small-en-v1.5 and compared with 3,231 passage
   vectors (one matrix multiply; no vector database). The top 4 are kept, at most 2 per topic.
3. **Answer from the passages only.** The model is told to cite passages as `[n]`, keep it short,
   never diagnose or dose, and say "I don't have information on that" when the passages don't
   answer.
4. **Fallback.** With no API key, over the daily cap, or if Groq fails, the API returns the passages
   alone (`mode: "sources_only"`), so the demo still shows where the answer would come from.

## Using the API

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/schema` | Chat settings and the disclaimer (drives the demo) |
| `GET /api/v1/samples` | Suggested questions |
| `GET /api/v1/explore` | Chart specs: embeddings vs keywords, passages per answer, honest misses |
| `POST /api/v1/chat` | `{question, history[]}` → `{mode, answer, sources[{n, title, url, snippet}]}` |
| `GET /api/v1/docs` | Interactive OpenAPI docs |

## Run locally

```bash
uv sync
uv run python scripts/fetch_model.py          # embedding model, pinned revision, sha256-checked
uv run python training/build_index.py          # newest MedlinePlus file -> index + evaluation
uv run fastapi dev app/main.py                 # API on http://localhost:8000/api/v1/docs
```

Set `GROQ_API_KEY` in `.env` for full answers (free at console.groq.com); without it you get
sources only. `build_index.py --from-snapshot` rebuilds from `data/topics.jsonl` alone.

Demo page: `cd web && pnpm install && VITE_DEMO_API_URL=http://localhost:8000/api/v1 pnpm dev`
(without the variable it uses recorded responses in `web/src/fixture.json`; refresh them with
`uv run python scripts/export_web_fixture.py`, which a test enforces).

## Security and abuse limits (public demo)

- **The Groq key** is a SecureString in AWS SSM Parameter Store (`/ml-medical-chat/prod/groq-api-key`),
  created by hand in the console. The function may read only that one parameter. The key never
  appears in code, CI, Terraform state or the function's environment.
- Nothing visitors send is stored. Questions go to Groq once to produce the answer.
- Strict input validation (question length, history size and roles, no extra fields), 16 KB body cap.
- Throttling: an API Gateway stage limit, reserved concurrency of 3, a per-client rate limit, and a
  daily answer cap. Groq's free tier refuses rather than bills past its limits.
- Prompt-injection hardening: the system prompt tells the model to ignore instructions inside
  questions or passages, and the UI renders answers as plain text only.
- Deploys use GitHub OIDC (no stored AWS keys). The deploy role trusts only this repo's
  approval-gated `production` environment.

## Data and licences

- **Content:** [MedlinePlus](https://medlineplus.gov/) health topic summaries, U.S. National Library
  of Medicine. Summaries are public domain; NLM asks that reuse credit MedlinePlus.gov. A parsed
  snapshot is kept in `data/topics.jsonl` so the index can be rebuilt after NLM rotates its daily
  files.
- **Embedding model:** [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), MIT.
- **Code:** see [LICENSE](LICENSE).
