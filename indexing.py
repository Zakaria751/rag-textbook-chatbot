import hashlib

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000       
CHUNK_OVERLAP = 200     
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DB_FOLDER = "chroma_db"
TOP_K = 4               
MIN_SIMILARITY = 0.25   


def load_and_split(pdf_path):
    pages = PyPDFLoader(pdf_path).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(pages)


def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL, encode_kwargs={"normalize_embeddings": True}
    )


def build_vector_store(pdf_path, embeddings):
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
    results = store.similarity_search_with_relevance_scores(question, k=TOP_K)
    if not results or results[0][1] < MIN_SIMILARITY:
        return []
    return [chunk for chunk, score in results]
