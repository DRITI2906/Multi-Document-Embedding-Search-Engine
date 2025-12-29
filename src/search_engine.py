"""
Vector Search Engine Module

Implements efficient similarity search over document embeddings.
Supports both FAISS-based search and fallback cosine similarity.
Results are ranked and include explanations for relevance.
"""

import os
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    FAISS_INDEX_FILE,
    DEFAULT_TOP_K,
    MIN_SIMILARITY_THRESHOLD
)

# FAISS is optional - we'll fall back to numpy if not available
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("FAISS not available, using cosine similarity fallback")


class SearchResult:
    """
    Represents a single search result with ranking info.
    """
    
    def __init__(
        self,
        filename: str,
        score: float,
        rank: int,
        content_preview: str = "",
        explanation: str = ""
    ):
        self.filename = filename
        self.score = score
        self.rank = rank
        self.content_preview = content_preview
        self.explanation = explanation
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'rank': self.rank,
            'filename': self.filename,
            'similarity_score': round(self.score, 4),
            'preview': self.content_preview,
            'explanation': self.explanation
        }


class VectorSearchEngine:
    """
    Search engine that finds similar documents based on vector embeddings.
    
    Uses FAISS for efficient approximate nearest neighbor search when
    available, otherwise falls back to exact cosine similarity computation.
    """
    
    def __init__(self, use_faiss: bool = True):
        """
        Initialize the search engine.
        
        Args:
            use_faiss: Whether to use FAISS (if available)
        """
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.index = None
        self.filenames = []  # Ordered list to map indices to filenames
        self.embeddings_matrix = None
        self.documents = {}  # For content previews
    
    def build_index(
        self,
        embeddings: Dict[str, np.ndarray],
        documents: Dict[str, str] = None
    ) -> None:
        """
        Create the search index from document embeddings.
        
        Args:
            embeddings: Dict mapping filename to embedding vector
            documents: Optional dict of document contents for previews
        """
        if not embeddings:
            raise ValueError("No embeddings provided to index")
        
        # Store documents for later previews
        if documents:
            self.documents = documents
        
        # Create ordered arrays
        self.filenames = list(embeddings.keys())
        embedding_list = [embeddings[f] for f in self.filenames]
        self.embeddings_matrix = np.vstack(embedding_list).astype('float32')
        
        num_docs, embedding_dim = self.embeddings_matrix.shape
        print(f"Building index for {num_docs} documents with {embedding_dim}-dim embeddings")
        
        if self.use_faiss:
            self._build_faiss_index(embedding_dim)
        else:
            # For cosine similarity, we just normalize the vectors
            self._normalize_embeddings()
        
        print("Search index ready")
    
    def _build_faiss_index(self, dim: int) -> None:
        """Create a FAISS index for fast similarity search."""
        # Normalize vectors for cosine similarity
        faiss.normalize_L2(self.embeddings_matrix)
        
        # Using IndexFlatIP for inner product (equivalent to cosine after normalization)
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings_matrix)
    
    def _normalize_embeddings(self) -> None:
        """Normalize embedding matrix for cosine similarity."""
        norms = np.linalg.norm(self.embeddings_matrix, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        self.embeddings_matrix = self.embeddings_matrix / norms
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = None,
        min_score: float = None
    ) -> List[SearchResult]:
        """
        Find the most similar documents to the query.
        
        Args:
            query_embedding: Vector representation of the query
            top_k: Number of results to return
            min_score: Minimum similarity threshold
        
        Returns:
            List of SearchResult objects sorted by relevance
        """
        if self.embeddings_matrix is None:
            raise RuntimeError("Index not built yet. Call build_index first.")
        
        top_k = top_k or DEFAULT_TOP_K
        min_score = min_score if min_score is not None else MIN_SIMILARITY_THRESHOLD
        
        # Normalize query vector
        query = query_embedding.reshape(1, -1).astype('float32')
        query_norm = np.linalg.norm(query)
        if query_norm > 0:
            query = query / query_norm
        
        if self.use_faiss:
            scores, indices = self._faiss_search(query, top_k)
        else:
            scores, indices = self._cosine_search(query, top_k)
        
        # Build result objects
        results = []
        rank = 1
        
        for idx, score in zip(indices, scores):
            if idx < 0 or idx >= len(self.filenames):
                continue  # Skip invalid indices
            
            if score < min_score:
                continue  # Skip low-relevance results
            
            filename = self.filenames[idx]
            preview = self._get_preview(filename)
            explanation = self._generate_explanation(score, rank)
            
            result = SearchResult(
                filename=filename,
                score=float(score),
                rank=rank,
                content_preview=preview,
                explanation=explanation
            )
            results.append(result)
            rank += 1
        
        return results
    
    def _faiss_search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Perform search using FAISS index."""
        faiss.normalize_L2(query)
        scores, indices = self.index.search(query, k)
        return scores[0], indices[0]
    
    def _cosine_search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback search using sklearn cosine similarity."""
        # Compute similarity with all documents
        similarities = np.dot(self.embeddings_matrix, query.T).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:k]
        top_scores = similarities[top_indices]
        
        return top_scores, top_indices
    
    def _get_preview(self, filename: str, max_length: int = 150) -> str:
        """Generate a short preview of the document content."""
        content = self.documents.get(filename, "")
        if len(content) > max_length:
            # Try to cut at a word boundary
            preview = content[:max_length]
            last_space = preview.rfind(' ')
            if last_space > max_length * 0.7:
                preview = preview[:last_space]
            return preview + "..."
        return content
    
    def _generate_explanation(self, score: float, rank: int) -> str:
        """
        Create a human-readable explanation for why this result was returned.
        """
        # Categorize the similarity score
        if score >= 0.8:
            relevance = "very high"
        elif score >= 0.6:
            relevance = "high"
        elif score >= 0.4:
            relevance = "moderate"
        elif score >= 0.2:
            relevance = "low"
        else:
            relevance = "minimal"
        
        explanation = f"Ranked #{rank} with {relevance} relevance (score: {score:.3f})."
        
        return explanation
    
    def save_index(self, filepath: str = None) -> None:
        """Save the FAISS index to disk (only works with FAISS)."""
        filepath = filepath or FAISS_INDEX_FILE
        
        if self.use_faiss and self.index is not None:
            faiss.write_index(self.index, filepath)
            print(f"FAISS index saved to {filepath}")
        else:
            print("Cannot save index: FAISS not in use or index not built")
    
    def load_index(self, filepath: str = None) -> bool:
        """Load a previously saved FAISS index."""
        filepath = filepath or FAISS_INDEX_FILE
        
        if not FAISS_AVAILABLE:
            return False
        
        if os.path.exists(filepath):
            self.index = faiss.read_index(filepath)
            self.use_faiss = True
            print(f"Loaded FAISS index from {filepath}")
            return True
        
        return False


# Testing the search engine
if __name__ == "__main__":
    # Create some dummy embeddings for testing
    test_embeddings = {
        'doc1.txt': np.random.randn(384).astype('float32'),
        'doc2.txt': np.random.randn(384).astype('float32'),
        'doc3.txt': np.random.randn(384).astype('float32'),
    }
    
    test_docs = {
        'doc1.txt': 'This is the first test document about technology.',
        'doc2.txt': 'Second document discusses science topics.',
        'doc3.txt': 'The third document covers various subjects.',
    }
    
    engine = VectorSearchEngine()
    engine.build_index(test_embeddings, test_docs)
    
    # Search with a random query
    query_vec = np.random.randn(384).astype('float32')
    results = engine.search(query_vec, top_k=2)
    
    print("\nSearch Results:")
    for r in results:
        print(f"  {r.rank}. {r.filename} (score: {r.score:.4f})")
        print(f"     {r.explanation}")
