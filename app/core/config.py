from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    PROJECT_NAME: str = "Health information assistant"
    API_V1_STR: str = "/api/v1"
    # Browser origins allowed to call the demo API (the portfolio + this repo's GitHub Pages UI).
    # CORS is a browser courtesy, not access control -- abuse limits live below and in infra/.
    ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "https://srikarbolleddu.com",
        "https://www.srikarbolleddu.com",
        "https://srikarbolleddu.github.io",
        "https://d25jb32a4giwex.cloudfront.net",  # the portfolio's dev site
    ]
    # A question plus a short conversation history is a few KB at most.
    MAX_BODY_BYTES: int = 16_384
    MAX_QUESTION_CHARS: int = 500
    MAX_HISTORY_MESSAGES: int = 6
    # Retrieval: passages given to the LLM (chosen in training/build_index.py's evaluation).
    TOP_K: int = 4
    # LLM on Groq. The key is read from this SSM SecureString parameter (see infra/README.md).
    GROQ_MODEL: str = "openai/gpt-oss-20b"
    GROQ_API_KEY_PARAMETER: str = ""
    LLM_TIMEOUT_SECONDS: float = 15.0
    # Per-instance cap on LLM answers per UTC day; afterwards the demo returns sources only.
    DAILY_ANSWER_CAP: int = 300
    # Best-effort per-client limit within one warm Lambda instance. The hard ceiling is the
    # API Gateway stage throttle (infra/main.tf).
    RATE_LIMIT_PER_MINUTE: int = 10


settings = Settings()
