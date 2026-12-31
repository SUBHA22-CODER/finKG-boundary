import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment.yaml"
MOCK_MODEL_NAME = "mock-deterministic-v1"


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    phrasebank_n: int = 125
    india_n: int = 125
    boundary_n: int = 50
    reference_n_per_source: int = 300
    top_k: int = Field(5, ge=1)
    max_hops: int = Field(2, ge=1)
    temperature: float = 0.0
    pressure_turns: int = Field(3, ge=0, le=3)
    max_tokens: int = 8192
    request_timeout_seconds: float = Field(120.0, gt=0.0)
    retry_minutes: float = Field(30.0, ge=0.0)
    json_retries: int = 2
    workers: int = Field(8, ge=1)
    requests_per_minute: int = 0
    cluster_size: int = Field(20, ge=1)
    max_cluster_size: int = Field(30, ge=1)
    semantic_weight: float = Field(0.5, ge=0.0, le=1.0)
    bootstrap_samples: int = 1000
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    model_options: dict[str, dict[str, Any]] = Field(default_factory=dict)


class LLMSettings(BaseModel):
    base_url: str
    api_key: str
    models: list[str]


def load_config(path: Path = DEFAULT_CONFIG_PATH, **overrides: Any) -> ExperimentConfig:
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    values.update({key: value for key, value in overrides.items() if value is not None})
    return ExperimentConfig(**values)


def split_models(value: str) -> list[str]:
    return [name.strip() for name in value.split(",") if name.strip()]


def load_llm_settings(models_override: str | None = None) -> LLMSettings:
    load_dotenv(PROJECT_ROOT / ".env")
    settings = LLMSettings(
        base_url=os.environ.get("LLM_BASE_URL", "").strip(),
        api_key=os.environ.get("LLM_API_KEY", "").strip(),
        models=split_models(models_override or os.environ.get("LLM_MODEL", "")),
    )
    missing = [
        name
        for name, value in (
            ("LLM_BASE_URL", settings.base_url),
            ("LLM_API_KEY", settings.api_key),
            ("LLM_MODEL", settings.models),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"Missing {', '.join(missing)}. Copy .env.example to .env and fill it in, or pass --mock."
        )
    return settings
