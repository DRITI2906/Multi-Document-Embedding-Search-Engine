"""
REST API for Document Search Engine

Provides HTTP endpoints for searching documents, managing the index,
and retrieving document information.
"""

import os
import sys
from flask import Flask, request, jsonify

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import API_HOST, API_PORT, DEBUG_MODE, DOCUMENTS_FOLDER
from src.preprocessor import DocumentPreprocessor
from src.embedding_generator import EmbeddingGenerator
from src.search_engine import VectorSearchEngine

app = Flask(__name__)

# Global instances for the search pipeline
preprocessor = None
embedding_gen = None
search_engine = None
is_initialized = False


def initialize_search_system():
    """
    Set up all components of the search system.
    This loads documents, generates embeddings, and builds the search index.
    """
    global preprocessor, embedding_gen, search_engine, is_initialized
    
    print("Initializing search system...")
    
    # Step 1: Load and preprocess documents
    preprocessor = DocumentPreprocessor()
    documents = preprocessor.load_all_documents()
    
    if not documents:
        print("Warning: No documents found. Add .txt files to the data folder.")
        is_initialized = False
        return False
    
    preprocessor.save_metadata_to_cache()
    
    # Step 2: Generate embeddings (with caching)
    embedding_gen = EmbeddingGenerator()
    metadata = preprocessor.get_all_metadata()
    embeddings = embedding_gen.generate_embeddings_for_documents(documents, metadata)
    
    # Step 3: Build search index
    search_engine = VectorSearchEngine(use_faiss=True)
    search_engine.build_index(embeddings, documents)
    
    is_initialized = True
    print("Search system ready!")
    return True


@app.route('/health', methods=['GET'])
def health_check():
    """Simple endpoint to check if the API is running."""
    return jsonify({
        'status': 'ok',
        'initialized': is_initialized,
        'message': 'Document Search API is running'
    })


@app.route('/search', methods=['GET', 'POST'])
def search_documents():
    """
    Search for documents matching a query.
    
    Query parameters (GET) or JSON body (POST):
        - query: The search query string (required)
        - top_k: Number of results to return (optional, default: 5)
        - min_score: Minimum similarity threshold (optional, default: 0.1)
    
    Returns:
        JSON with search results including relevance scores and explanations
    """
    if not is_initialized:
        return jsonify({
            'error': 'Search system not initialized',
            'message': 'No documents loaded. Add documents and restart.'
        }), 503
    
    # Handle both GET and POST
    if request.method == 'POST':
        data = request.get_json() or {}
        query_text = data.get('query', '')
        top_k = data.get('top_k', 5)
        min_score = data.get('min_score', 0.1)
    else:
        query_text = request.args.get('query', '')
        top_k = int(request.args.get('top_k', 5))
        min_score = float(request.args.get('min_score', 0.1))
    
    if not query_text.strip():
        return jsonify({
            'error': 'Missing query',
            'message': 'Please provide a query parameter'
        }), 400
    
    # Convert query to embedding
    query_embedding = embedding_gen.generate_embedding(query_text)
    
    # Perform search
    results = search_engine.search(query_embedding, top_k=top_k, min_score=min_score)
    
    # Format response
    response = {
        'query': query_text,
        'result_count': len(results),
        'results': [r.to_dict() for r in results]
    }
    
    return jsonify(response)


@app.route('/documents', methods=['GET'])
def list_documents():
    """List all indexed documents with their metadata."""
    if not is_initialized:
        return jsonify({
            'error': 'System not initialized',
            'documents': []
        }), 503
    
    metadata = preprocessor.get_all_metadata()
    categories = preprocessor.get_categories()
    doc_list = []
    
    for doc_id, meta in metadata.items():
        doc_list.append({
            'doc_id': doc_id,
            'filename': meta.get('filename', ''),
            'category': meta.get('category', ''),
            'original_length': meta.get('original_length', 0),
            'cleaned_length': meta.get('cleaned_length', 0)
        })
    
    return jsonify({
        'total_documents': len(doc_list),
        'categories': categories,
        'documents': doc_list
    })


@app.route('/document/<filename>', methods=['GET'])
def get_document(filename):
    """Retrieve content and metadata for a specific document."""
    if not is_initialized:
        return jsonify({'error': 'System not initialized'}), 503
    
    content = preprocessor.get_document_content(filename)
    metadata = preprocessor.get_document_metadata(filename)
    
    if content is None:
        return jsonify({
            'error': 'Document not found',
            'filename': filename
        }), 404
    
    return jsonify({
        'filename': filename,
        'content': content,
        'metadata': metadata
    })


@app.route('/refresh', methods=['POST'])
def refresh_index():
    """
    Reload documents and rebuild the search index.
    Use this after adding new documents to the folder.
    """
    try:
        success = initialize_search_system()
        if success:
            return jsonify({
                'status': 'success',
                'message': 'Search index refreshed successfully'
            })
        else:
            return jsonify({
                'status': 'partial',
                'message': 'Refresh completed but no documents found'
            })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/stats', methods=['GET'])
def get_stats():
    """Return statistics about the indexed documents."""
    if not is_initialized:
        return jsonify({'error': 'System not initialized'}), 503
    
    metadata = preprocessor.get_all_metadata()
    categories = preprocessor.get_categories()
    
    total_docs = len(metadata)
    total_chars = sum(m.get('cleaned_length', 0) for m in metadata.values())
    avg_length = total_chars // total_docs if total_docs > 0 else 0
    
    # Count documents per category
    category_counts = {}
    for cat in categories:
        category_counts[cat] = len(preprocessor.get_documents_by_category(cat))
    
    return jsonify({
        'total_documents': total_docs,
        'total_characters': total_chars,
        'average_document_length': avg_length,
        'embedding_dimension': embedding_gen.get_embedding_dimension() if embedding_gen else 0,
        'categories': categories,
        'documents_per_category': category_counts
    })


def run_server():
    """Start the Flask API server."""
    # Initialize on startup
    initialize_search_system()
    
    print(f"\nStarting API server at http://{API_HOST}:{API_PORT}")
    print("Available endpoints:")
    print("  GET  /health        - Check API status")
    print("  GET  /search?query= - Search documents")
    print("  POST /search        - Search with JSON body")
    print("  GET  /documents     - List all documents")
    print("  GET  /document/<name> - Get document content")
    print("  POST /refresh       - Rebuild search index")
    print("  GET  /stats         - Get index statistics")
    
    app.run(host=API_HOST, port=API_PORT, debug=DEBUG_MODE)


if __name__ == '__main__':
    run_server()
