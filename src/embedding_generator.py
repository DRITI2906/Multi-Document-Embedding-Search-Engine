"""
Embedding Generator with Caching Support

This module handles the generation of document embeddings using
a sentence transformer model. It includes a smart caching mechanism
that avoids recomputing embeddings for unchanged documents.
"""

import os
import pickle
import numpy as np
from typing import Dict, List, Optional, Tuple
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_CACHE_FILE,
    CACHE_DIR
)


class EmbeddingCache:
    """
    Manages the caching of document embeddings.
    
    The cache stores embeddings along with document hashes.
    When a document hasn't changed (same hash), we skip embedding
    regeneration and load from cache instead.
    """
    
    def __init__(self, cache_file: str = None):
        """
        Initialize the cache manager.
        
        Args:
            cache_file: Path to the pickle file for storing embeddings.
        """
        self.cache_file = cache_file or EMBEDDINGS_CACHE_FILE
        self.cache = {}  # Maps filename -> {'hash': str, 'embedding': np.array}
        
        # Try to load existing cache
        self._load_cache()
    
    def _load_cache(self) -> None:
        """Load cached embeddings from disk if available."""
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, 'rb') as f:
                    self.cache = pickle.load(f)
                print(f"Loaded {len(self.cache)} cached embeddings")
            except Exception as e:
                print(f"Warning: Could not load cache: {e}")
                self.cache = {}
    
    def _save_cache(self) -> None:
        """Persist embeddings cache to disk."""
        # Make sure the cache directory exists
        cache_dir = os.path.dirname(self.cache_file)
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        with open(self.cache_file, 'wb') as f:
            pickle.dump(self.cache, f)
    
    def get_cached_embedding(self, filename: str, doc_hash: str) -> Optional[np.ndarray]:
        """
        Retrieve cached embedding if the document hasn't changed.
        
        Args:
            filename: Name of the document
            doc_hash: Current hash of the document content
        
        Returns:
            The cached embedding if valid, None otherwise
        """
        if filename in self.cache:
            cached = self.cache[filename]
            # Check if the hash matches (document unchanged)
            if cached.get('hash') == doc_hash:
                return cached['embedding']
        return None
    
    def store_embedding(self, filename: str, doc_hash: str, embedding: np.ndarray) -> None:
        """
        Store an embedding in the cache.
        
        Args:
            filename: Document identifier
            doc_hash: Hash of the current content
            embedding: The computed embedding vector
        """
        self.cache[filename] = {
            'hash': doc_hash,
            'embedding': embedding
        }
    
    def save(self) -> None:
        """Write the current cache state to disk."""
        self._save_cache()
        print(f"Saved {len(self.cache)} embeddings to cache")
    
    def clear(self) -> None:
        """Remove all cached embeddings."""
        self.cache = {}
        if os.path.exists(self.cache_file):
            os.remove(self.cache_file)


class EmbeddingGenerator:
    """
    Generates embeddings for documents using a transformer model.
    
    Uses sentence-transformers library with caching to avoid
    redundant computation for unchanged documents.
    """
    
    def __init__(self, model_name: str = None):
        """
        Set up the embedding generator.
        
        Args:
            model_name: Name of the sentence-transformers model to use.
        """
        self.model_name = model_name or EMBEDDING_MODEL_NAME
        self.model = None  # Lazy loading
        self.cache = EmbeddingCache()
        self.embeddings = {}  # filename -> embedding array
    
    def _load_model(self) -> None:
        """Load the embedding model (done lazily to save memory)."""
        if self.model is None:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print("Model loaded successfully")
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Create an embedding vector for a single text.
        
        Args:
            text: The input text to embed
        
        Returns:
            Numpy array containing the embedding
        """
        self._load_model()
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def generate_embeddings_for_documents(
        self,
        documents: Dict[str, str],
        metadata: Dict[str, Dict]
    ) -> Dict[str, np.ndarray]:
        """
        Generate embeddings for a collection of documents.
        
        Uses caching to skip unchanged documents.
        
        Args:
            documents: Dict mapping filename to document text
            metadata: Dict with document metadata (including hashes)
        
        Returns:
            Dict mapping filename to embedding arrays
        """
        self._load_model()
        
        docs_to_embed = []
        filenames_to_embed = []
        
        # First pass: check what needs embedding
        for filename, content in documents.items():
            doc_hash = metadata.get(filename, {}).get('content_hash', '')
            
            # Try to get from cache
            cached = self.cache.get_cached_embedding(filename, doc_hash)
            
            if cached is not None:
                self.embeddings[filename] = cached
            else:
                # Need to compute this one
                docs_to_embed.append(content)
                filenames_to_embed.append(filename)
        
        # Report cache effectiveness
        cached_count = len(documents) - len(docs_to_embed)
        if cached_count > 0:
            print(f"Loaded {cached_count} embeddings from cache")
        
        # Batch embed all new documents
        if docs_to_embed:
            print(f"Generating embeddings for {len(docs_to_embed)} documents...")
            new_embeddings = self.model.encode(docs_to_embed, convert_to_numpy=True)
            
            # Store new embeddings
            for idx, filename in enumerate(filenames_to_embed):
                embedding = new_embeddings[idx]
                doc_hash = metadata.get(filename, {}).get('content_hash', '')
                
                self.embeddings[filename] = embedding
                self.cache.store_embedding(filename, doc_hash, embedding)
            
            # Persist the cache
            self.cache.save()
        
        return self.embeddings
    
    def get_embedding(self, filename: str) -> Optional[np.ndarray]:
        """Retrieve the embedding for a specific document."""
        return self.embeddings.get(filename)
    
    def get_all_embeddings(self) -> Dict[str, np.ndarray]:
        """Return all computed embeddings."""
        return self.embeddings
    
    def get_embedding_dimension(self) -> int:
        """Return the size of embedding vectors."""
        self._load_model()
        return self.model.get_sentence_embedding_dimension()


# Quick test
if __name__ == "__main__":
    gen = EmbeddingGenerator()
    sample = "This is a test sentence to embed"
    emb = gen.generate_embedding(sample)
    print(f"Generated embedding with shape: {emb.shape}")
