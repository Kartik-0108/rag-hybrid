from pathlib import Path
from typing import Literal

from pydantic import AnyHttpUrl, Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    raw_dir: Path = Path("data/raw")
    chunks_path: Path = Path("data/processed/chunks.jsonl")
    chats_db_path: Path = Path("data/chats.db")
    eval_dataset_path: Path = Path("eval/dataset.json")
    eval_reports_dir: Path = Path("eval/reports")
    qdrant_url: AnyHttpUrl | None = None
    qdrant_path: Path = Path("data/qdrant")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache: Path = Path("data/models")
    rrf_k: PositiveInt = 60
    bm25_top_k: PositiveInt = 30
    dense_top_k: PositiveInt = 30
    rerank_pool: PositiveInt = 30
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    min_rerank_score: float = Field(0.0, allow_inf_nan=False)
    min_evidence_overlap: float = Field(0.15, ge=0, le=1)
    llm_provider: Literal["openai", "anthropic"] = "openai"
    openai_model: str | None = None
    openai_base_url: str | None = None
    openai_reasoning_effort: str | None = None
    anthropic_model: str | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None


def settings_for_run(sample: bool) -> Settings:
    config = Settings()
    if sample:
        config.raw_dir = Path("eval/sample/raw")
        config.chunks_path = Path("data/processed/sample.jsonl")
        config.eval_dataset_path = Path("eval/dataset.json")
    return config

