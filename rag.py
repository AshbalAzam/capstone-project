import os
import glob
from pathlib import Path
from dotenv import load_dotenv

# Import LangChain utilities for loading, splitting, embedding, and storing
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Fallback import for Chroma vector store depending on installed packages
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma

# Load environment variables (from .env file if it exists)
load_dotenv()

# Set up directories relative to this file
BASE_DIR = Path(__file__).resolve().parent
SUPPORTING_ASSETS_DIR = BASE_DIR / "supporting_assets"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"


def load_support_pdfs():
    """
    Scans the supporting_assets/ docs, runbooks, and incidents subdirectories for PDFs,
    loads them, and attaches metadata (source filename, category folder, and page number).
    """
    categories = ["docs", "runbooks", "incidents"]
    documents = []

    for category in categories:
        category_dir = SUPPORTING_ASSETS_DIR / category
        if not category_dir.exists():
            print(f"Warning: Category directory {category_dir} does not exist.")
            continue

        # Find all PDF files in this category directory
        pdf_pattern = str(category_dir / "*.pdf")
        pdf_files = glob.glob(pdf_pattern)

        for file_path in pdf_files:
            file_name = os.path.basename(file_path)
            try:
                # Use PyPDFLoader to load the PDF page by page
                loader = PyPDFLoader(file_path)
                pages = loader.load()

                for page_idx, page in enumerate(pages):
                    # Attach specific metadata fields requested
                    page.metadata["source"] = file_name
                    page.metadata["category"] = category
                    page.metadata["page"] = page_idx
                    documents.append(page)
            except Exception as e:
                print(f"Error loading {file_name}: {e}")

    return documents


def chunk_documents(documents):
    """
    Splits document pages into smaller chunks to fit embedding models and LLM contexts.
    Uses chunk_size=500 and chunk_overlap=50.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return text_splitter.split_documents(documents)


def get_embeddings():
    """
    Initializes and returns the HuggingFaceEmbeddings using the requested model:
    sentence-transformers/all-MiniLM-L6-v2
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_vector_store():
    """
    Instantiates and returns the Chroma vector store pointing to the persistent directory.
    """
    embeddings = get_embeddings()
    # Initialize Chroma db with persistence
    db = Chroma(
        persist_directory=str(CHROMA_DB_DIR),
        embedding_function=embeddings
    )
    return db


def build_vector_store():
    """
    Builds the vector store. If Chroma is empty, it loads PDFs, chunks them,
    generates embeddings, and saves them to the persistent directory.
    """
    db = get_vector_store()

    # Check if the database is currently empty
    existing_data = db.get()
    if not existing_data or not existing_data.get("ids"):
        print("Chroma index is empty. Loading PDFs and creating embeddings...")
        
        # 1. Load PDFs
        raw_docs = load_support_pdfs()
        print(f"Loaded {len(raw_docs)} pages from PDFs.")
        
        # 2. Split documents into chunks
        chunks = chunk_documents(raw_docs)
        print(f"Created {len(chunks)} chunks from loaded pages.")
        
        # 3. Add chunks to the vector store
        db.add_documents(chunks)
        
        # 4. Trigger manual persistence if the database supports it
        if hasattr(db, "persist") and callable(db.persist):
            db.persist()
            
        print("Chroma database successfully built and persisted.")
    else:
        # Chroma is already populated, so we just load it
        num_chunks = len(existing_data.get("ids", []))
        print(f"Chroma database already populated with {num_chunks} chunks.")

    return db


def search_support_docs(query, k=5, category=None):
    """
    Performs similarity search against the support documents.
    Optionally filters by the specified category (e.g., 'docs', 'runbooks', 'incidents').
    
    Returns a list of matching chunks formatted with content, source, category, page, and score.
    """
    db = get_vector_store()
    
    # Construct metadata filter if a category filter is provided
    search_filter = None
    if category:
        search_filter = {"category": category}

    # similarity_search_with_score returns a list of (Document, score) tuples.
    # Note: Chroma score is L2 distance (lower score = higher similarity)
    results = db.similarity_search_with_score(query, k=k, filter=search_filter)

    formatted_results = []
    for doc, score in results:
        formatted_results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source"),
            "category": doc.metadata.get("category"),
            "page": doc.metadata.get("page", 0),
            "score": round(float(score), 4)
        })

    return formatted_results


if __name__ == "__main__":
    print("--- Starting Module 1 Standalone Test (rag.py) ---")
    
    # 1. Build or open the vector store
    print("Building or loading the persistent vector store...")
    vector_store = build_vector_store()
    
    # 2. Print total number of indexed chunks
    all_data = vector_store.get()
    chunks_count = len(all_data.get("ids", []))
    print(f"Total indexed chunks in Chroma: {chunks_count}")
    
    # 3. Perform the requested test search
    test_query = "What does ORD-500 mean?"
    print(f"\nRunning search for: '{test_query}'...")
    search_results = search_support_docs(test_query, k=3)
    
    print("\nBest Results retrieved:")
    for idx, res in enumerate(search_results, start=1):
        print(f"\n[{idx}] Category: {res['category']} | Source: {res['source']} | Page: {res['page']} | Score (Distance): {res['score']}")
        print(f"Content:\n{res['content']}")
    print("\n--- Module 1 Standalone Test Finished ---")
