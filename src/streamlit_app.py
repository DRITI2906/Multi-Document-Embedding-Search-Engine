"""
Streamlit Frontend for Document Search Engine

A modern, interactive web interface for semantic document search.
"""

import streamlit as st
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessor import DocumentPreprocessor
from src.embedding_generator import EmbeddingGenerator
from src.search_engine import VectorSearchEngine

# Page configuration
st.set_page_config(
    page_title="Document Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium look
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Search result cards */
    .result-card {
        background: linear-gradient(145deg, #1e2a4a, #2a3f6f);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border-left: 4px solid #00d4ff;
        box-shadow: 0 4px 20px rgba(0, 212, 255, 0.15);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0, 212, 255, 0.25);
    }
    
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.75rem;
    }
    
    .result-title {
        color: #00d4ff;
        font-size: 1.1rem;
        font-weight: 600;
        margin: 0;
    }
    
    .result-score {
        background: linear-gradient(135deg, #00d4ff, #7b2cbf);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .result-category {
        background: rgba(123, 44, 191, 0.3);
        color: #c77dff;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.75rem;
        margin-left: 0.5rem;
    }
    
    .result-preview {
        color: #b8c5d6;
        font-size: 0.95rem;
        line-height: 1.6;
        margin: 0.75rem 0;
    }
    
    .result-explanation {
        color: #8899aa;
        font-size: 0.85rem;
        font-style: italic;
        border-top: 1px solid rgba(255,255,255,0.1);
        padding-top: 0.75rem;
        margin-top: 0.75rem;
    }
    
    /* Stats cards */
    .stat-card {
        background: linear-gradient(145deg, #1e2a4a, #2a3f6f);
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid rgba(0, 212, 255, 0.2);
    }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff, #7b2cbf);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .stat-label {
        color: #8899aa;
        font-size: 0.85rem;
        margin-top: 0.25rem;
    }
    
    /* Category badges */
    .category-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        margin: 0.25rem;
        border-radius: 20px;
        font-size: 0.9rem;
        font-weight: 500;
    }
    
    .category-business { background: linear-gradient(135deg, #2ecc71, #27ae60); color: white; }
    .category-entertainment { background: linear-gradient(135deg, #e74c3c, #c0392b); color: white; }
    .category-politics { background: linear-gradient(135deg, #3498db, #2980b9); color: white; }
    .category-sport { background: linear-gradient(135deg, #f39c12, #d68910); color: white; }
    .category-tech { background: linear-gradient(135deg, #9b59b6, #8e44ad); color: white; }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom header */
    .custom-header {
        text-align: center;
        padding: 2rem 0;
        margin-bottom: 2rem;
    }
    
    .custom-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff 0%, #7b2cbf 50%, #ff6b6b 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    }
    
    .custom-header p {
        color: #8899aa;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_search_system():
    """Initialize the search components (cached for performance)."""
    preprocessor = DocumentPreprocessor()
    documents = preprocessor.load_all_documents()
    
    if not documents:
        return None, None, None, {}
    
    preprocessor.save_metadata_to_cache()
    
    embedding_gen = EmbeddingGenerator()
    metadata = preprocessor.get_all_metadata()
    embeddings = embedding_gen.generate_embeddings_for_documents(documents, metadata)
    
    search_engine = VectorSearchEngine(use_faiss=True)
    search_engine.build_index(embeddings, documents)
    
    return preprocessor, embedding_gen, search_engine, documents


def get_category_color(category: str) -> str:
    """Return CSS class for category badge."""
    colors = {
        'business': 'category-business',
        'entertainment': 'category-entertainment',
        'politics': 'category-politics',
        'sport': 'category-sport',
        'tech': 'category-tech'
    }
    return colors.get(category.lower(), 'category-tech')


def render_result_card(result, rank: int):
    """Render a single search result as a styled card."""
    # Extract category from filename (format: category/filename.txt)
    parts = result.filename.split('/')
    category = parts[0] if len(parts) > 1 else 'unknown'
    
    st.markdown(f"""
    <div class="result-card">
        <div class="result-header">
            <div>
                <span class="result-title">#{rank} {result.filename}</span>
                <span class="result-category">{category}</span>
            </div>
            <span class="result-score">{result.score:.1%} match</span>
        </div>
        <p class="result-preview">{result.content_preview}...</p>
        <p class="result-explanation">💡 {result.explanation}</p>
    </div>
    """, unsafe_allow_html=True)


def main():
    # Header
    st.markdown("""
    <div class="custom-header">
        <h1>🔍 Document Search Engine</h1>
        <p>Semantic search powered by AI embeddings</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize system
    with st.spinner("🚀 Loading search engine..."):
        preprocessor, embedding_gen, search_engine, documents = initialize_search_system()
    
    if not documents:
        st.error("❌ No documents found. Please add .txt files to the data folder.")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Search Settings")
        
        num_results = st.slider(
            "Number of results",
            min_value=1,
            max_value=20,
            value=5,
            help="How many search results to display"
        )
        
        min_score = st.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
            help="Filter out results below this similarity score"
        )
        
        st.markdown("---")
        st.markdown("### 📁 Categories")
        
        categories = preprocessor.get_categories()
        
        for cat in categories:
            count = len(preprocessor.get_documents_by_category(cat))
            badge_class = get_category_color(cat)
            st.markdown(f"""
            <span class="category-badge {badge_class}">{cat} ({count})</span>
            """, unsafe_allow_html=True)
    
    # Main search area
    col1, col2 = st.columns([4, 1])
    
    with col1:
        query = st.text_input(
            "🔎 Enter your search query",
            placeholder="e.g., artificial intelligence, stock market trends, sports championships...",
            label_visibility="collapsed"
        )
    
    with col2:
        search_clicked = st.button("🔍 Search", type="primary", use_container_width=True)
    
    # Perform search
    if query and (search_clicked or query):
        with st.spinner("🔎 Searching..."):
            query_embedding = embedding_gen.generate_embedding(query)
            results = search_engine.search(
                query_embedding,
                top_k=num_results,
                min_score=min_score
            )
        
        if results:
            st.markdown(f"### 📄 Found {len(results)} results for *\"{query}\"*")
            st.markdown("---")
            
            for idx, result in enumerate(results, 1):
                render_result_card(result, idx)
        else:
            st.warning(f"🔍 No results found for \"{query}\". Try a different query or lower the minimum similarity threshold.")
    
    elif not query:
        # Show welcome message
        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #8899aa;">
            <h3>👋 Welcome to the Document Search Engine</h3>
            <p>Enter a query above to search through your documents using semantic understanding.</p>
            <p style="font-size: 0.9rem; margin-top: 1rem;">
                Try queries like: "machine learning applications", "economic trends", "football championships"
            </p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
