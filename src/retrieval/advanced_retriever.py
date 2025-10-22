import pickle
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

DB_FAISS_PATH = "vectorstore/db_faiss"
CHUNKS_PATH = "vectorstore/chunks.pkl"

def initialize_hybrid_retriever():
    """
    Initializes and returns a hybrid retriever combining FAISS and BM25.
    """
    # Load the pre-computed FAISS index
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    faiss_db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    faiss_retriever = faiss_db.as_retriever(search_kwargs={'k': 3})

    # Load the pre-computed chunks for BM25
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    
    # Initialize the BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 3

    # Initialize the Ensemble Retriever
    # The weights determine how much to trust each retriever. 0.5/0.5 is a good start.
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )
    
    return ensemble_retriever

from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

class ReRanker:
    def __init__(self, model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        """Initializes the Cross-Encoder model."""
        self.model = CrossEncoder(model_name, max_length=512)

    def rerank(self, query: str, documents: list[Document], top_k: int = 3) -> list[Document]:
        """
        Re-ranks a list of documents based on a query.
        
        Args:
            query: The user's query.
            documents: Documents retrieved from the hybrid search.
            top_k: The number of documents to return.

        Returns:
            The top_k most relevant documents.
        """
        if not documents:
            return []

        # Create pairs of [query, document_text] for scoring
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Combine documents with their scores and sort
        doc_scores = list(zip(documents, scores))
        sorted_docs = sorted(doc_scores, key=lambda x: x[1], reverse=True)
        
        # Return the top k documents
        return [doc for doc, score in sorted_docs[:top_k]]

HYDE_PROMPT_TEMPLATE = """
As a medical expert, please write a brief, ideal passage that answers the user's question.
This passage should be concise and directly address the core of the question.
Question: {question}
Passage:
"""
hyde_prompt = PromptTemplate(template=HYDE_PROMPT_TEMPLATE, input_variables=["question"])

def get_hyde_chain(llm):
    """
    Creates a LangChain chain for generating a hypothetical document.
    """
    return hyde_prompt | llm | StrOutputParser()