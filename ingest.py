import warnings
warnings.filterwarnings("ignore")

"""
ingest.py — VittMitra AI
========================
RAG Data Ingestion Pipeline
----------------------------
This script is a ONE-TIME (or refresh) utility that:
  1. Reads all financial literacy documents from the DATA_DIR directory.
  2. Splits them into overlapping text chunks for optimal retrieval.
  3. Generates dense vector embeddings using a local sentence-transformer model.
  4. Persists the resulting FAISS index to disk for the agent to query at runtime.

Run this script once before starting the Streamlit app:
  $ python ingest.py

Supported file formats: .txt, .pdf
"""

import logging
import sys
import time
from pathlib import Path

# ── Third-party imports ──────────────────────────────────────────────────────
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ── Project imports ───────────────────────────────────────────────────────────
from config import (
    DATA_DIR,
    VECTOR_STORE_PATH,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL_NAME,
)

# ── Logging Configuration ─────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Load all documents from the DATA_DIR
# ─────────────────────────────────────────────────────────────────────────────

def load_documents(data_dir: Path) -> list:
    """
    Loads all supported documents (.txt, .pdf) from the given directory.

    Args:
        data_dir: Path to the directory containing source documents.

    Returns:
        A list of LangChain Document objects.

    Raises:
        FileNotFoundError: If the data directory does not exist or is empty.
    """
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}\n"
            f"Please create the directory and add financial literacy documents."
        )

    logger.info("Note: To maintain VittMitra's targeted responses, ensure all documents here are strictly related to finance and digital payments.")
    documents = []

    # ── Load .txt files ───────────────────────────────────────────────────────
    txt_files = list(data_dir.glob("*.txt"))
    if txt_files:
        logger.info(f"Found {len(txt_files)} .txt file(s). Loading...")
        for txt_file in txt_files:
            try:
                loader = TextLoader(str(txt_file), encoding="utf-8")
                docs = loader.load()
                # Attach a clean source filename for traceability
                for doc in docs:
                    doc.metadata["source"] = txt_file.name
                documents.extend(docs)
                logger.info(f"  ✓ Loaded: {txt_file.name} ({len(docs)} document chunk(s))")
            except Exception as exc:
                logger.warning(f"  ✗ Skipping {txt_file.name}: {exc}")

    # ── Load .pdf files ───────────────────────────────────────────────────────
    pdf_files = list(data_dir.glob("*.pdf"))
    if pdf_files:
        logger.info(f"Found {len(pdf_files)} .pdf file(s). Loading...")
        for pdf_file in pdf_files:
            try:
                loader = PyPDFLoader(str(pdf_file))
                docs = loader.load()
                for doc in docs:
                    doc.metadata["source"] = pdf_file.name
                documents.extend(docs)
                logger.info(f"  ✓ Loaded: {pdf_file.name} ({len(docs)} page(s))")
            except Exception as exc:
                logger.warning(f"  ✗ Skipping {pdf_file.name}: {exc}")

    if not documents:
        raise FileNotFoundError(
            f"No supported documents (.txt or .pdf) found in: {data_dir}\n"
            f"Please add financial literacy documents to the data/ directory."
        )

    logger.info(f"Total raw documents loaded: {len(documents)}")
    return documents


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Split documents into overlapping text chunks
# ─────────────────────────────────────────────────────────────────────────────

def split_documents(documents: list) -> list:
    """
    Splits raw documents into smaller, overlapping chunks suitable for
    embedding and retrieval.

    The RecursiveCharacterTextSplitter tries to split on paragraph boundaries
    first, then sentence boundaries, then words — preserving semantic coherence.

    Args:
        documents: List of LangChain Document objects.

    Returns:
        A list of smaller Document chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,           # Maximum characters per chunk
        chunk_overlap=CHUNK_OVERLAP,     # Characters shared between adjacent chunks
        # Priority order: paragraph → sentence → word boundaries
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        length_function=len,
        add_start_index=True,            # Track character offset for debugging
    )

    chunks = splitter.split_documents(documents)
    logger.info(
        f"Document splitting complete: {len(documents)} doc(s) → "
        f"{len(chunks)} chunk(s) "
        f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Create and persist the FAISS vector store
# ─────────────────────────────────────────────────────────────────────────────

def build_vector_store(chunks: list, vector_store_path: Path) -> None:
    """
    Generates embeddings for each chunk using a local HuggingFace model
    and persists the FAISS index to disk.

    The embedding model (all-MiniLM-L6-v2) runs entirely on CPU — no GPU
    or paid API required. It is ~90 MB and is downloaded once from HuggingFace
    Hub on first run, then cached locally.

    Args:
        chunks: List of Document chunks to embed.
        vector_store_path: Directory path where the FAISS index will be saved.
    """
    logger.info(
        f"Loading embedding model: '{EMBEDDING_MODEL_NAME}' "
        f"(downloads ~90 MB on first run)..."
    )

    # Initialize the local embedding model
    # device='cpu' is explicit to ensure compatibility without CUDA
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,  # Cosine similarity works on normalized vectors
            "batch_size": 32,              # Process 32 chunks at a time
        },
    )

    logger.info(f"Embedding {len(chunks)} chunks — this may take 1–3 minutes on CPU...")
    start_time = time.time()

    # Create the FAISS index from documents + embeddings in one call
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    elapsed = time.time() - start_time
    logger.info(f"Embedding complete in {elapsed:.1f}s.")

    # Persist to disk so the agent can load it without re-embedding
    vector_store_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(vector_store_path))
    logger.info(f"FAISS index saved to: {vector_store_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Ingestion Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_ingestion() -> None:
    """
    Full ingestion pipeline:
      load documents → split chunks → embed → persist FAISS index.
    """
    logger.info("=" * 60)
    logger.info("VittMitra AI — Document Ingestion Pipeline Starting")
    logger.info("=" * 60)
    logger.info(f"Source directory : {DATA_DIR}")
    logger.info(f"Vector store path: {VECTOR_STORE_PATH}")
    logger.info(f"Embedding model  : {EMBEDDING_MODEL_NAME}")
    logger.info("-" * 60)

    try:
        # Step 1: Load source documents
        documents = load_documents(DATA_DIR)

        # Step 2: Split into retrievable chunks
        chunks = split_documents(documents)

        # Step 3: Embed and persist
        build_vector_store(chunks, VECTOR_STORE_PATH)

        logger.info("=" * 60)
        logger.info("✅ Ingestion complete! You can now start the Streamlit app.")
        logger.info("   Run: streamlit run app.py")
        logger.info("=" * 60)

    except FileNotFoundError as exc:
        logger.error(f"❌ File error: {exc}")
        sys.exit(1)
    except Exception as exc:
        logger.error(f"❌ Unexpected error during ingestion: {exc}", exc_info=True)
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_ingestion()