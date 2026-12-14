"""Application settings loaded from the environment."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_host: str = "0.0.0.0"
    app_port: int = 8000
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/wb_reviews"

    wb_base_urls: str = "https://feedbacks2.wb.ru,https://feedbacks1.wb.ru"
    wb_timeout_seconds: float = 15
    wb_page_size: int = 100

    llm_provider: str = "openrouter"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    llm_model: str = "openai/gpt-oss-120b:free"
    llm_timeout_seconds: float = 120

    def wildberries_hosts(self) -> list[str]:
        return [item.strip().rstrip("/") for item in self.wb_base_urls.split(",") if item.strip()]

    def resolved_llm_provider(self) -> str:
        name = self.llm_provider.strip().lower()
        if name in {"openai", "openrouter"}:
            return "openrouter"
        return name


@lru_cache
def get_settings() -> Settings:
    return Settings()
