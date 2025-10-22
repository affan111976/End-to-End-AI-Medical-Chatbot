from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
from datetime import datetime, timedelta
from pydantic import BaseModel
from typing import Dict, Any, List
from dotenv import load_dotenv
load_dotenv()

# --- Import all necessary chatbot modules ---
from langchain_mistralai import ChatMistralAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate
import os

from src.retrieval.advanced_retriever import initialize_hybrid_retriever, ReRanker, get_hyde_chain
from src.intent_classifier.classifier import intent_classifier
from src.database.user_manager import SessionManager, UserManager

app = FastAPI(title="AI Medical Chatbot API")

chatbot_components = {}

# --- Configuration ---
SECRET_KEY = "a_very_secret_key_that_should_be_in_an_env_file"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Initialize managers
user_manager = UserManager()
session_manager = SessionManager()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# --- Pydantic Models ---
class UserCreate(BaseModel):
    username: str
    email: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str
    user_id: str

class ChatQuery(BaseModel):
    query: str
    session_id: str | None = None

# --- Utility Functions (MUST be defined BEFORE endpoints) ---
def create_access_token(data: dict, expires_delta: timedelta | None = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme)):
    """Dependency to get current authenticated user"""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("id")
        if user_id is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    user = user_manager.get_user_by_id(user_id)
    if user is None:
        raise credentials_exception
    return user

def get_response(components: Dict[str, Any], query: str) -> tuple[str, List[Dict]]:
    """Generates a response using intent classification and RAG pipeline"""
    try:
        intent = intent_classifier.predict(query)
        print(f"INFO:     Detected Intent: {intent}")

        if intent in ["greeting", "goodbye", "thanks"]:
            responses = {
                "greeting": "Hello! How can I help you with your medical questions today?",
                "goodbye": "Goodbye! Stay healthy.",
                "thanks": "You're welcome!"
            }
            return responses[intent], []
        
        hypothetical_doc = components["hyde_chain"].invoke({"question": query})
        retrieved_docs = components["retriever"].invoke(hypothetical_doc)
        reranked_docs = components["reranker"].rerank(query, retrieved_docs, top_k=3)

        if not reranked_docs:
            return "I could not find relevant information for your query. Please try rephrasing it.", []

        response = components["qa_chain"].invoke({"context": reranked_docs, "question": query})
        source_documents = [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in reranked_docs]
        
        return response, source_documents

    except Exception as e:
        print(f"ERROR:    Error during response generation: {e}")
        return f"An error occurred while processing your request: {e}", []

# --- Startup Event ---
@app.on_event("startup")
def startup_event():
    """Load AI models and components when the API server starts"""
    print("INFO:     Loading AI models and RAG components...")
    
    llm = ChatMistralAI(
        model="mistral-large-latest",
        temperature=0.1,
        api_key=os.environ.get("MISTRALI_API_KEY"),
    )
    
    qa_prompt = PromptTemplate(
        template="Use the following context to answer the question. Be professional, empathetic, and concise. If the answer is not in the context, say you don't know.\n\nContext: {context}\nQuestion: {question}\nAnswer:",
        input_variables=["context", "question"]
    )
    
    chatbot_components["retriever"] = initialize_hybrid_retriever()
    chatbot_components["reranker"] = ReRanker()
    chatbot_components["hyde_chain"] = get_hyde_chain(llm)
    chatbot_components["qa_chain"] = create_stuff_documents_chain(llm, qa_prompt)
    
    print("INFO:     AI models and RAG components loaded successfully.")

# --- API Endpoints (NOW get_current_user is already defined) ---
@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    user = user_manager.authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user['username'], "id": user['id']}, 
        expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer", "user_id": user['id']}

@app.post("/users/")
async def create_user_endpoint(user: UserCreate):
    created_user = user_manager.create_user(user.username, user.email, user.password)
    if not created_user:
        raise HTTPException(status_code=400, detail="Username or email already exists.")
    return {"username": created_user['username'], "message": "User created successfully."}

@app.get("/users/me")
async def read_users_me(current_user: dict = Depends(get_current_user)):
    """Returns the data for the currently authenticated user"""
    return current_user

@app.get("/users/sessions")
async def get_user_sessions(current_user: dict = Depends(get_current_user)):
    """Get all sessions for the current user"""
    user_id = current_user.get("id")
    sessions = session_manager.get_user_sessions(user_id, limit=100)
    return sessions

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str, current_user: dict = Depends(get_current_user)):
    """Delete a session"""
    user_id = current_user.get("id")
    success = session_manager.delete_session(session_id, user_id)
    
    if success:
        return {"message": "Session deleted successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found or unauthorized")

@app.post("/chat/")
async def handle_chat(query: ChatQuery, current_user: dict = Depends(get_current_user)):
    """Handles a user's chat query by processing it through the RAG pipeline"""
    if not chatbot_components:
        raise HTTPException(status_code=503, detail="Chatbot components are not initialized.")
    
    session_id = query.session_id
    user_id = current_user.get("id")

    if not session_id:
        new_session = session_manager.create_session(user_id, f"Chat about '{query.query[:30]}...'")
        if not new_session:
            raise HTTPException(status_code=500, detail="Could not create a new chat session.")
        session_id = new_session['id']

    response, sources = get_response(chatbot_components, query.query)
    session_manager.save_message(session_id, query.query, response, sources)
    
    return {"response": response, "sources": sources, "session_id": session_id}

@app.get("/sessions/{session_id}/messages")
async def get_messages_for_session(session_id: str, current_user: dict = Depends(get_current_user)):
    """Get messages for a specific session"""
    messages = session_manager.get_session_messages(session_id)
    if messages is None:
        raise HTTPException(status_code=404, detail="Session not found or you do not have permission.")
    return messages