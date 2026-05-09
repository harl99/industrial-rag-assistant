from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CHROMA_DB_DIR = DATA_DIR / "chroma_db"


# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"
GENERATION_MODEL = "mistral"
EMBEDDING_MODEL = "nomic-embed-text"


# RAG configuration
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K_RESULTS = 5
