from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "qwen2.5:7b"
    EMBEDDING_MODEL: str = "nomic-embed-text"
    DOCS_DIR: str = "./docs"
    CHROMA_DIR: str = "./chroma_db"

    class Config:
        env_file = ".env"

settings = Settings()
