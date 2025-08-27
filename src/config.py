# src/config.py
# Configuration settings for the RAG system

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class for RAG system settings"""
    
    # Google Drive Configuration
    # IMPORTANT: Update this with your Google Drive folder ID
    GOOGLE_DRIVE_FOLDER_ID = os.getenv("GOOGLE_DRIVE_FOLDER_ID", "YOUR_GOOGLE_DRIVE_FOLDER_ID_HERE")
    
    # Elasticsearch Configuration
    ELASTIC_HOST = os.getenv("ELASTIC_HOST", "http://localhost:9200")
    ELASTIC_USERNAME = os.getenv("ELASTIC_USERNAME", "elastic")
    ELASTIC_PASSWORD = os.getenv("ELASTIC_PASSWORD", "changeme")
    ELASTIC_INDEX_NAME = os.getenv("ELASTIC_INDEX_NAME", "rag_documents")
    
    # Chunking Configuration
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))  # Tokens per chunk
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))  # Token overlap between chunks
    
    # Embedding Model Configuration
    DENSE_EMBEDDING_MODEL = os.getenv("DENSE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # LLM Configuration
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.1")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"
    
    # Retrieval Configuration
    TOP_K = int(os.getenv("TOP_K", "5"))  # Number of chunks to retrieve
    RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")  # "elser_only" or "hybrid"
    
    # API Configuration
    API_HOST = os.getenv("API_HOST", "0.0.0.0")
    API_PORT = int(os.getenv("API_PORT", "8000"))
    
    # UI Configuration
    UI_PORT = int(os.getenv("UI_PORT", "8501"))
    
    # Google Drive API Credentials
    # Path to your credentials.json file for Google Drive API
    GOOGLE_CREDENTIALS_PATH = os.getenv("GOOGLE_CREDENTIALS_PATH", "credentials.json")
    
    # Guardrails Configuration
    MAX_RESPONSE_LENGTH = int(os.getenv("MAX_RESPONSE_LENGTH", "500"))
    CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.3"))
    
    # Logging Configuration
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    @classmethod
    def validate(cls):
        """Validate required configuration settings"""
        if cls.GOOGLE_DRIVE_FOLDER_ID == "YOUR_GOOGLE_DRIVE_FOLDER_ID_HERE":
            raise ValueError("Please set GOOGLE_DRIVE_FOLDER_ID in .env file or config.py")
        
        return True