import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Production RAG Knowledge Assistant"
    API_V1_STR: str = "/api/v1"
    
    # Vector store configuration
    VECTOR_STORE_DIR: str = os.path.join(os.getcwd(), "data", "vector_store")
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K_RESULTS: int = 3
    
    # Embedding Configuration
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    
    # LLM Settings (Mock fallback supported out of the box)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "mock-key")
    LLM_MODEL: str = "gpt-3.5-turbo"
    USE_MOCK_LLM: bool = True
    
    class Config:
        case_sensitive = True

settings = Settings()
