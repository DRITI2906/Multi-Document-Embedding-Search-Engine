"""
Configuration settings for the document search engine.
All paths and model settings are stored here for easy modification.
"""

import os

# Get the base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Folder where raw text documents are stored (contains category subfolders)
DOCUMENTS_FOLDER = os.path.join(BASE_DIR, "data")

# Cache directory for storing embeddings and metadata
CACHE_DIR = os.path.join(BASE_DIR, "cache")

# File paths for cached data
EMBEDDINGS_CACHE_FILE = os.path.join(CACHE_DIR, "embeddings_cache.pkl")
METADATA_CACHE_FILE = os.path.join(CACHE_DIR, "document_metadata.json")
FAISS_INDEX_FILE = os.path.join(CACHE_DIR, "faiss_index.bin")

# Embedding model configuration
# Using a lightweight model that works well for semantic search
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Search settings
DEFAULT_TOP_K = 5  # How many results to return by default
MIN_SIMILARITY_THRESHOLD = 0.1  # Ignore results below this similarity

# API settings
API_HOST = "127.0.0.1"
API_PORT = 5000
DEBUG_MODE = True
