import os
from pathlib import Path

from dotenv import load_dotenv



PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

STORAGE_DIR = PROJECT_ROOT / "storage"
FAISS_INDEX_DIR = STORAGE_DIR / "faiss_index"



load_dotenv(PROJECT_ROOT / ".env")



EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DEVICE = os.getenv(
    "EMBEDDING_DEVICE",
    "cpu"
)



CHUNK_SIZE = int(
    os.getenv("CHUNK_SIZE", "200")
)

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", "40")
)




TOP_K = int(
    os.getenv("TOP_K", "5")
)




def validate_config():

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")

    if CHUNK_OVERLAP < 0:
        raise ValueError("CHUNK_OVERLAP cannot be negative.")

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    if TOP_K <= 0:
        raise ValueError("TOP_K must be greater than zero.")