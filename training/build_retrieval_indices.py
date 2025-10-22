import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import pickle

DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"
CHUNKS_PATH = "vectorstore/chunks.pkl"

def build_indices():
    """
    Loads documents, creates chunks, and builds FAISS and BM25-ready indices.
    """
    print("Loading PDF documents...")
    loader = DirectoryLoader(DATA_PATH, glob='*.pdf', loader_cls=PyPDFLoader)
    documents = loader.load()
    print(type(documents))
    print(len(documents))
    
    print("Creating text chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    text_chunks = text_splitter.split_documents(documents)
    print(type(text_chunks))
    print(len(text_chunks))
    print(text_chunks[0])
    
    # Save the chunks for BM25 Retriever
    print(f"Saving {len(text_chunks)} chunks to {CHUNKS_PATH}...")
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(text_chunks, f)
   
    print("Creating FAISS vector store...")
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(text_chunks, embedding_model)
    print(type(db))
    
    db.save_local(DB_FAISS_PATH)
    
    print("✅ Build complete. FAISS index and chunks file are ready.")
    
if __name__ == "__main__":
    if not os.path.exists('vectorstore'):
        os.makedirs('vectorstore')
    build_indices()