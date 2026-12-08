from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    GOOGLE_API_KEY: str
    LLM_MODEL: str = "gemini-2.5-flash"
    EMBEDDING_MODEL: str = "models/text-embedding-004"
    DOCS_DIR: str = "/app/docs"
    CHROMA_DIR: str = "/app/chroma_db"

    class Config:
        env_file = ".env"

settings = Settings()
