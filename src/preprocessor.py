"""
Document Preprocessor Module

This module handles loading and cleaning text documents from a folder.
It performs text normalization, removes HTML tags, and computes document hashes
for cache invalidation purposes.
"""

import os
import re
import hashlib
import json
from typing import Dict, List, Optional
from bs4 import BeautifulSoup

from src.config import DOCUMENTS_FOLDER, METADATA_CACHE_FILE


class DocumentPreprocessor:
    """
    Handles document loading, cleaning, and metadata extraction.
    
    The preprocessor reads .txt files from category subfolders,
    cleans the content, and generates metadata including a hash
    that can be used to detect content changes.
    """
    
    def __init__(self, docs_folder: str = None):
        """
        Initialize the preprocessor with a folder path.
        
        Args:
            docs_folder: Path to the folder containing category subfolders.
                        Falls back to config default if not specified.
        """
        self.docs_folder = docs_folder or DOCUMENTS_FOLDER
        self.documents = {}  # doc_id -> cleaned text
        self.metadata = {}   # doc_id -> metadata dict
    
    def _compute_hash(self, text: str) -> str:
        """
        Generate a SHA256 hash of the document content.
        This hash helps us detect if a document has been modified.
        """
        return hashlib.sha256(text.encode('utf-8')).hexdigest()
    
    def _strip_html_tags(self, text: str) -> str:
        """
        Remove any HTML tags from the text using BeautifulSoup.
        Some documents might contain HTML formatting that we want to strip out.
        """
        # Only process if it looks like it might contain HTML
        if '<' in text and '>' in text:
            soup = BeautifulSoup(text, 'lxml')
            return soup.get_text(separator=' ')
        return text
    
    def _clean_text(self, raw_text: str) -> str:
        """
        Apply all cleaning steps to normalize the document text.
        
        Steps:
        1. Strip HTML tags if present
        2. Convert to lowercase for consistent matching
        3. Collapse multiple whitespace into single spaces
        4. Remove leading/trailing whitespace
        """
        # Step 1: Remove HTML
        text = self._strip_html_tags(raw_text)
        
        # Step 2: Lowercase everything
        text = text.lower()
        
        # Step 3: Replace multiple spaces, tabs, newlines with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Step 4: Trim whitespace
        text = text.strip()
        
        return text
    
    def load_single_document(self, filepath: str, category: str = None) -> Optional[Dict]:
        """
        Load and process a single document file.
        
        Returns a dict with the cleaned text and metadata,
        or None if the file couldn't be processed.
        """
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                raw_content = f.read()
        except Exception as e:
            print(f"Warning: Could not read file {filepath}: {e}")
            return None
        
        if not raw_content.strip():
            return None  # Skip empty files
        
        cleaned = self._clean_text(raw_content)
        filename = os.path.basename(filepath)
        
        # Create a unique document ID using category and filename
        doc_id = f"{category}/{filename}" if category else filename
        
        doc_data = {
            'doc_id': doc_id,
            'filename': filename,
            'filepath': filepath,
            'category': category,
            'content': cleaned,
            'original_length': len(raw_content),
            'cleaned_length': len(cleaned),
            'content_hash': self._compute_hash(cleaned)
        }
        
        return doc_data
    
    def load_all_documents(self) -> Dict[str, str]:
        """
        Scan the documents folder and load all .txt files from category subfolders.
        
        Returns a dictionary mapping document IDs to their cleaned content.
        """
        if not os.path.exists(self.docs_folder):
            raise FileNotFoundError(f"Documents folder not found: {self.docs_folder}")
        
        self.documents.clear()
        self.metadata.clear()
        
        total_docs = 0
        categories_found = []
        
        # Get all subdirectories (categories)
        for item in os.listdir(self.docs_folder):
            category_path = os.path.join(self.docs_folder, item)
            
            # Skip if not a directory
            if not os.path.isdir(category_path):
                continue
            
            # Skip cache folder if it exists inside data
            if item == 'cache':
                continue
                
            category = item
            categories_found.append(category)
            
            # Get all .txt files in this category folder
            txt_files = [f for f in os.listdir(category_path) if f.endswith('.txt')]
            
            for filename in txt_files:
                filepath = os.path.join(category_path, filename)
                doc_data = self.load_single_document(filepath, category)
                
                if doc_data:
                    doc_id = doc_data['doc_id']
                    self.documents[doc_id] = doc_data['content']
                    self.metadata[doc_id] = {
                        'doc_id': doc_id,
                        'filename': filename,
                        'filepath': filepath,
                        'category': category,
                        'original_length': doc_data['original_length'],
                        'cleaned_length': doc_data['cleaned_length'],
                        'content_hash': doc_data['content_hash']
                    }
                    total_docs += 1
        
        if not categories_found:
            print(f"No category folders found in {self.docs_folder}")
            return {}
        
        print(f"Found {len(categories_found)} categories: {', '.join(categories_found)}")
        print(f"Successfully loaded {total_docs} documents")
        
        return self.documents
    
    def get_document_list(self) -> List[str]:
        """Return list of all loaded document IDs (category/filename format)."""
        return list(self.documents.keys())
    
    def get_document_content(self, doc_id: str) -> Optional[str]:
        """Get the cleaned content of a specific document by its ID."""
        return self.documents.get(doc_id)
    
    def get_document_metadata(self, doc_id: str) -> Optional[Dict]:
        """Get metadata for a specific document by its ID."""
        return self.metadata.get(doc_id)
    
    def get_all_metadata(self) -> Dict[str, Dict]:
        """Return metadata for all documents."""
        return self.metadata
    
    def get_categories(self) -> List[str]:
        """Return list of unique categories found in the documents."""
        categories = set()
        for doc_id, meta in self.metadata.items():
            if meta.get('category'):
                categories.add(meta['category'])
        return sorted(list(categories))
    
    def get_documents_by_category(self, category: str) -> Dict[str, str]:
        """Return all documents belonging to a specific category."""
        result = {}
        for doc_id, content in self.documents.items():
            meta = self.metadata.get(doc_id, {})
            if meta.get('category') == category:
                result[doc_id] = content
        return result
    
    def save_metadata_to_cache(self) -> None:
        """Persist metadata to a JSON file for later reference."""
        cache_dir = os.path.dirname(METADATA_CACHE_FILE)
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        with open(METADATA_CACHE_FILE, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2)
        
        print(f"Metadata saved to {METADATA_CACHE_FILE}")
    
    def load_metadata_from_cache(self) -> Optional[Dict]:
        """Load previously saved metadata from cache file."""
        if not os.path.exists(METADATA_CACHE_FILE):
            return None
        
        with open(METADATA_CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)


# Quick test when running this module directly
if __name__ == "__main__":
    preprocessor = DocumentPreprocessor()
    docs = preprocessor.load_all_documents()
    
    if docs:
        print(f"\nCategories: {preprocessor.get_categories()}")
        print("\nSample document preview:")
        sample_id = list(docs.keys())[0]
        sample_text = docs[sample_id][:200] + "..." if len(docs[sample_id]) > 200 else docs[sample_id]
        print(f"  {sample_id}: {sample_text}")
