# Multi-Document Embedding Search Engine

A lightweight search engine that uses semantic embeddings to find relevant documents. Built with caching to avoid redundant embedding computation and supports both CLI and REST API interfaces.

## Overview

This project implements a document search system with the following features:

- **Semantic Search**: Uses sentence transformers to understand document meaning, not just keywords
- **Smart Caching**: Embeddings are cached locally and only recomputed when documents change
- **Fast Retrieval**: FAISS indexing for efficient similarity search across hundreds of documents
- **Dual Interface**: Use via command line or REST API depending on your needs
- **Result Explanations**: Each search result includes a human-readable explanation of relevance

## Project Structure

```
ExpA/
├── data/
│   ├── business/       # Category folder with .txt documents
│   ├── entertainment/  # Category folder with .txt documents
│   ├── politics/       # Category folder with .txt documents
│   ├── sport/          # Category folder with .txt documents
│   └── tech/           # Category folder with .txt documents
├── cache/              # Auto-generated: stores embeddings and index
├── src/
│   ├── config.py       # Configuration settings
│   ├── preprocessor.py # Document loading and cleaning
│   ├── embedding_generator.py # Embedding creation with caching
│   ├── search_engine.py      # Vector similarity search
│   ├── streamlit_app.py      # Streamlit web UI
│   ├── api.py          # Flask REST API
│   └── cli.py          # Command line interface
├── requirements.txt
└── README.md
```
### 📸 Screenshots

![Terminal 1](screenshots/1.jpeg)
![Terminal 2](screenshots/2.jpeg)
![Landing Page](screenshots/3.jpeg)
![Report](screenshots/4.jpeg)
![Chatbot](screenshots/5.jpeg)


## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- Flask (REST API)
- Streamlit (Web UI)
- NumPy (Array operations)
- sentence-transformers (Embedding model)
- faiss-cpu (Vector search)
- beautifulsoup4 + lxml (HTML cleaning)

### 2. Add Your Documents

Organize your text documents in category subfolders under `data/`:

```
data/
├── business/
│   ├── 001.txt
│   ├── 002.txt
│   └── ...
├── tech/
│   ├── 001.txt
│   └── ...
└── (any category folders with .txt files)
```

Each subfolder represents a category. Documents are identified by `category/filename` format.

### 3. Run the Search Engine

**Option A: Streamlit Web UI** (Recommended)

```bash
streamlit run src/streamlit_app.py
```

Then access at `http://localhost:8501`

**Option B: Command Line Interface**

```bash
# Interactive mode
python src/cli.py -i

# Single query
python src/cli.py -q "artificial intelligence" -t 5
```

**Option C: REST API**

```bash
python src/api.py
```

Then access at `http://127.0.0.1:5000`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Check if API is running |
| `/search` | GET/POST | Search documents |
| `/documents` | GET | List all indexed documents |
| `/document/<name>` | GET | Get specific document content |
| `/refresh` | POST | Reload documents and rebuild index |
| `/stats` | GET | Get index statistics |

### Search Example

```bash
# GET request
curl "http://127.0.0.1:5000/search?query=space+exploration&top_k=3"

# POST request
curl -X POST http://127.0.0.1:5000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "top_k": 5}'
```

Response format:

```json
{
  "query": "machine learning",
  "result_count": 3,
  "results": [
    {
      "rank": 1,
      "filename": "doc_042_comp_ai.txt",
      "similarity_score": 0.7234,
      "preview": "neural networks form the basis of...",
      "explanation": "Ranked #1 with high relevance (score: 0.723)..."
    }
  ]
}
```

## Design Choices

### Embedding Model

I chose `all-MiniLM-L6-v2` from sentence-transformers for several reasons:
- Balanced speed and accuracy
- Produces 384-dimensional embeddings (compact but effective)
- Works well for semantic similarity tasks
- Runs efficiently on CPU

### Caching Strategy

The caching system uses document hashes to detect changes:

1. Each document gets a SHA256 hash of its cleaned content
2. Before computing embeddings, we check if the hash exists in cache
3. Only modified or new documents trigger embedding regeneration
4. Cache is stored as a pickle file for fast loading

This design means:
- First run is slower (all embeddings computed)
- Subsequent runs are fast (cache loaded)
- Adding new documents only embeds the new ones

### Search Algorithm

When FAISS is available:
- Uses `IndexFlatIP` with normalized vectors for cosine similarity
- Provides O(n) exact search, suitable for 100-200 documents
- For larger collections, could switch to approximate methods

Fallback (no FAISS):
- Uses sklearn's cosine similarity
- Same results, slightly slower
- Ensures the system works everywhere

### Text Preprocessing

Documents go through several cleaning steps:
1. HTML tag removal (using BeautifulSoup)
2. Lowercase conversion
3. Whitespace normalization
4. Trimming

This ensures consistent matching regardless of original formatting.

## Configuration

Edit `src/config.py` to customize:

```python
# Folder paths
DOCUMENTS_FOLDER = "data/docs"
CACHE_DIR = "cache"

# Embedding model
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Search defaults
DEFAULT_TOP_K = 5
MIN_SIMILARITY_THRESHOLD = 0.1

# API settings
API_HOST = "127.0.0.1"
API_PORT = 5000
```
