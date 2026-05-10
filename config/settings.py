"""
Configuration settings for the fraud detection system
"""
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings."""
    
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_TITLE: str = "Fraud Detection API"
    API_VERSION: str = "1.0.0"
    
    # GROQ API Configuration
    GROQ_API_KEY: Optional[str] = None
    REASONING_MODEL: str = "llama-3.3-70b-versatile"
    REPORTING_MODEL: str = "openai/gpt-oss-20b"
    
    # Admin Configuration
    ADMIN_USERNAME: str = "abhinav"
    ADMIN_PASSWORD: str = "admin@123"
    SECRET_KEY: str = "fraud-detection-secret-key-change-in-production-2024"
    
    # Model Configuration
    BERT_MODEL_PATH: str = "final_fraud_model"
    BERT_BASE_MODEL: str = "distilbert-base-uncased"
    BERT_BYPASS_THRESHOLD: float = 50.0
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_DIR: str = "logs"
    LOG_FILE: str = "fraud_detection.log"
    
    # Data Configuration
    TEST_DATASET_PATH: str = "Data/test_dataset.json"
    AGENT_LOGS_PATH: str = "logs/agent_actions"
    
    # Processing Configuration
    BATCH_SIZE: int = 32
    MAX_SEQUENCE_LENGTH: int = 512
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()

