import os
import glob
from pathlib import Path
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()

# Set up directories relative to this file
BASE_DIR = Path(__file__).resolve().parent
SUPPORTING_ASSETS_DIR = BASE_DIR / "supporting_assets"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"


def load_support_pdfs():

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
                loader = PyPDFLoader(file_path)
                pages = loader.load()

                for page_idx, page in enumerate(pages):
                    page.metadata["source"] = file_name
                    page.metadata["category"] = category
                    page.metadata["page"] = page_idx
                    documents.append(page)
            except Exception as e:
                print(f"Error loading {file_name}: {e}")

    return documents


def chunk_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return text_splitter.split_documents(documents)


def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


def get_vector_store():
    embeddings = get_embeddings()
    # Initialize Chroma db with persistence
    db = Chroma(
        persist_directory=str(CHROMA_DB_DIR),
        embedding_function=embeddings
    )
    return db


def build_vector_store():

    db = get_vector_store()

    existing_data = db.get()
    if not existing_data:
        print("Loading PDFs and creating embeddings.")
        
        raw_docs = load_support_pdfs()
        
        chunks = chunk_documents(raw_docs)
        print(chunks)
        
        db.add_documents(chunks)
            
        print("Chroma database successfully built and persisted.")
    else:
        num_chunks = len(existing_data.get("ids", []))
        print(f"vector DB already exist.")
        # print(num_chunks)

    return db


def search_support_docs(query, k=5, category=None):

    db = get_vector_store()
    
    search_filter = None
    if category:
        search_filter = {"category": category}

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
    vector_store = build_vector_store()
    
    #number of indexed chunks
    all_data = vector_store.get()
    chunks_count = len(all_data.get("ids", []))
    print(f"Total indexed chunks in Chroma: {chunks_count}")
    
    #requested test search
    test_query = "What does ORD-500 mean?"
    print(f"\nRunning search for: '{test_query}'...")
    search_results = search_support_docs(test_query, k=3)
    
    for idx, res in enumerate(search_results, start=1):
        print(f"\n[{idx}] Category: {res['category']} | Source: {res['source']} | Page: {res['page']} | Score (Distance): {res['score']}")
        print(f"Content:\n{res['content']}")
