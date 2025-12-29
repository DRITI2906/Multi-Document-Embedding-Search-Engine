"""
Command Line Interface for Document Search Engine

Provides a simple terminal-based interface for searching documents
without needing to run the full API server.
"""

import argparse
import sys
import os

# Make sure we can import from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessor import DocumentPreprocessor
from src.embedding_generator import EmbeddingGenerator
from src.search_engine import VectorSearchEngine


class SearchCLI:
    """
    Interactive command line interface for the search engine.
    """
    
    def __init__(self):
        self.preprocessor = None
        self.embedding_gen = None
        self.search_engine = None
        self.ready = False
    
    def setup(self):
        """Initialize all search components."""
        print("=" * 50)
        print("Document Search Engine - Initialization")
        print("=" * 50)
        
        # Load documents
        print("\n[1/3] Loading documents...")
        self.preprocessor = DocumentPreprocessor()
        
        try:
            documents = self.preprocessor.load_all_documents()
        except FileNotFoundError as e:
            print(f"Error: {e}")
            return False
        
        if not documents:
            print("No documents found. Please add .txt files to the data folder.")
            return False
        
        self.preprocessor.save_metadata_to_cache()
        
        # Generate embeddings
        print("\n[2/3] Generating embeddings (this may take a moment)...")
        self.embedding_gen = EmbeddingGenerator()
        metadata = self.preprocessor.get_all_metadata()
        embeddings = self.embedding_gen.generate_embeddings_for_documents(documents, metadata)
        
        # Build index
        print("\n[3/3] Building search index...")
        self.search_engine = VectorSearchEngine(use_faiss=True)
        self.search_engine.build_index(embeddings, documents)
        
        self.ready = True
        print("\n" + "=" * 50)
        print("Setup complete! Ready to search.")
        print("=" * 50)
        return True
    
    def search(self, query: str, num_results: int = 5):
        """Perform a search and display results."""
        if not self.ready:
            print("Search engine not initialized.")
            return
        
        print(f"\nSearching for: '{query}'")
        print("-" * 40)
        
        # Create query embedding
        query_vec = self.embedding_gen.generate_embedding(query)
        
        # Execute search
        results = self.search_engine.search(query_vec, top_k=num_results)
        
        if not results:
            print("No relevant documents found.")
            return
        
        print(f"Found {len(results)} result(s):\n")
        
        for result in results:
            # Extract category from doc_id (format: category/filename)
            doc_id = result.filename
            if '/' in doc_id:
                category, filename = doc_id.split('/', 1)
                print(f"[{result.rank}] {filename} ({category})")
            else:
                print(f"[{result.rank}] {doc_id}")
            
            print(f"    Score: {result.score:.4f}")
            print(f"    Preview: {result.content_preview}")
            print(f"    {result.explanation}")
            print()
    
    def interactive_mode(self):
        """Run an interactive search session."""
        if not self.ready:
            print("Please run setup first.")
            return
        
        print("\nEntering interactive mode. Type 'quit' or 'exit' to stop.\n")
        
        while True:
            try:
                query = input("Enter search query: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nExiting...")
                break
            
            if not query:
                continue
            
            if query.lower() in ('quit', 'exit', 'q'):
                print("Goodbye!")
                break
            
            # Check for special commands
            if query.lower() == 'list':
                self.list_documents()
                continue
            
            if query.lower() == 'stats':
                self.show_stats()
                continue
            
            # Regular search
            self.search(query)
    
    def list_documents(self):
        """Display all indexed documents grouped by category."""
        if not self.ready:
            print("Not initialized.")
            return
        
        categories = self.preprocessor.get_categories()
        total_docs = len(self.preprocessor.get_document_list())
        
        print(f"\nIndexed documents ({total_docs} total across {len(categories)} categories):")
        
        for category in categories:
            docs_in_cat = self.preprocessor.get_documents_by_category(category)
            print(f"\n  [{category.upper()}] - {len(docs_in_cat)} documents")
            
            # Show first few docs in each category
            shown = 0
            for doc_id in sorted(docs_in_cat.keys())[:3]:
                meta = self.preprocessor.get_document_metadata(doc_id)
                length = meta.get('cleaned_length', 0) if meta else 0
                print(f"    - {doc_id} ({length} chars)")
                shown += 1
            
            remaining = len(docs_in_cat) - shown
            if remaining > 0:
                print(f"    ... and {remaining} more")
        
        print()
    
    def show_stats(self):
        """Show index statistics."""
        if not self.ready:
            print("Not initialized.")
            return
        
        metadata = self.preprocessor.get_all_metadata()
        categories = self.preprocessor.get_categories()
        total_docs = len(metadata)
        total_chars = sum(m.get('cleaned_length', 0) for m in metadata.values())
        
        print(f"\nIndex Statistics:")
        print(f"  Categories: {len(categories)} ({', '.join(categories)})")
        print(f"  Documents indexed: {total_docs}")
        print(f"  Total characters: {total_chars:,}")
        print(f"  Average length: {total_chars // total_docs if total_docs else 0} chars")
        print(f"  Embedding dimension: {self.embedding_gen.get_embedding_dimension()}")
        
        print(f"\n  Documents per category:")
        for cat in categories:
            count = len(self.preprocessor.get_documents_by_category(cat))
            print(f"    {cat}: {count}")
        print()


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description="Document Search Engine - CLI Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --interactive              Start interactive search mode
  python cli.py --query "machine learning" Search for specific query
  python cli.py --query "AI" --top 10      Get top 10 results

Interactive mode commands:
  list   - Show all indexed documents
  stats  - Display index statistics
  quit   - Exit the program
        """
    )
    
    parser.add_argument(
        '-q', '--query',
        type=str,
        help='Search query to run'
    )
    
    parser.add_argument(
        '-t', '--top',
        type=int,
        default=5,
        help='Number of results to return (default: 5)'
    )
    
    parser.add_argument(
        '-i', '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all indexed documents'
    )
    
    args = parser.parse_args()
    
    # Initialize the search engine
    cli = SearchCLI()
    if not cli.setup():
        sys.exit(1)
    
    # Handle different modes
    if args.list:
        cli.list_documents()
    elif args.query:
        cli.search(args.query, num_results=args.top)
    elif args.interactive:
        cli.interactive_mode()
    else:
        # Default to interactive if no specific action
        cli.interactive_mode()


if __name__ == '__main__':
    main()
