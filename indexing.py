"""
Part 1 (Zakaria): from the PDF chapter to a searchable vector database.
PDF -> text -> overlapping chunks -> embeddings -> ChromaDB -> retrieval
"""
import hashlib

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000       # characters in each chunk
CHUNK_OVERLAP = 200     # characters shared between neighbouring chunks
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_FOLDER = "chroma_db"
TOP_K = 4               # number of chunks retrieved for each question
MIN_SIMILARITY = 0.25   # below this, the question is treated as unrelated


def load_and_split(pdf_path):
    """Read the PDF page by page and divide the text into overlapping chunks."""
    pages = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(pages)


def load_embedding_model():
    """Load the Sentence Transformers model that converts text into vectors."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True}
    )


def build_vector_store(pdf_path, embeddings):
    """Store the chunk embeddings in ChromaDB. Each PDF has its own collection."""
    with open(pdf_path, "rb") as file:
        pdf_id = hashlib.md5(file.read()).hexdigest()

    store = Chroma(
        collection_name=f"chapter_{pdf_id}",
        embedding_function=embeddings,
        persist_directory=DB_FOLDER,
        collection_metadata={"hnsw:space": "cosine"},
    )
    # Index the chapter only the first time it is uploaded.
    if not store.get(limit=1)["ids"]:
        chunks = load_and_split(pdf_path)
        if not chunks:
            raise ValueError("No text was found in this PDF (it may be scanned images).")
        store.add_documents(chunks)
    return store


def retrieve(store, question):
    """Return the most similar chunks, or an empty list if nothing is relevant."""
    results = store.similarity_search_with_relevance_scores(question, k=TOP_K)
    if not results or results[0][1] < MIN_SIMILARITY:
        return []
    return [chunk for chunk, score in results]
