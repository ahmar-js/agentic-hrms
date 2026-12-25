"""Settings, read from the .env file in the project root."""
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICIES_DIR = PROJECT_ROOT / "docs" / "policies"

# Size of chunks.embedding. Changing it means altering that column and
# re-embedding every chunk, so it is a constant and not an .env setting.
EMBEDDING_DIMENSIONS = 1536


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "agentic_hrms"
    postgres_user: str = "postgres"
    postgres_password: SecretStr

    openai_api_key: SecretStr = SecretStr("")
    embedding_model: str = "text-embedding-3-large"
    rewrite_model: str = "gpt-6-luna"  # rewords the question for the search
    answer_model: str = "gpt-6.2-sol"

    output_folder: str = "output"  # reports and files to read, in the project

    # The organisation whose policies are loaded. Will come from login later.
    org_slug: str = "igate"
    org_name: str = "iGATE Technologies"

    def database_url(self, database: str | None = None) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=database or self.postgres_db,
        )


settings = Settings()
OUTPUT_ROOT = PROJECT_ROOT / settings.output_folder
