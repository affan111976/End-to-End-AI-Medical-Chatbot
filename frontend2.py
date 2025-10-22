import streamlit as st
import os
from datetime import datetime
import time
import base64
import json
from typing import Dict, Any, List
import logging
import torch
import requests
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import PromptTemplate

try:
    from src.database.database import init_database
    from src.database.user_manager import UserManager, SessionManager, FeedbackManager
    from src.utils.pdf_generator import generate_session_pdf, generate_user_summary_pdf
    from src.utils.validators import validator
    from src.retrieval.advanced_retriever import initialize_hybrid_retriever, ReRanker, get_hyde_chain
    from src.intent_classifier.classifier import intent_classifier
    from src.utils.encryption import decrypt_data
    from src.summarizer.summarizer import get_huggingface_summary, extract_text_from_pdf
except ImportError:
    st.error("A critical module was not found. Please ensure the application is run from the project's root directory and all dependencies are installed.")
    st.stop()

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

# Page configuration (must be the first Streamlit command)
st.set_page_config(
    page_title="AI Medical Chatbot",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize singleton managers for database interaction
user_manager = UserManager()
session_manager = SessionManager()
feedback_manager = FeedbackManager()


st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1E3A8A; text-align: center; margin-bottom: 1rem; font-weight: bold; }
    .warning-box { background-color: #FFFBEB; border-left: 5px solid #F59E0B; border-radius: 5px; padding: 1rem; margin: 1rem 0; }
    .source-doc { background-color: #F9FAFB; border-radius: 5px; padding: 0.75rem; margin: 0.5rem 0; font-size: 0.9rem; border: 1px solid #E5E7EB; }
</style>
""", unsafe_allow_html=True)


# Caching for Performance 
@st.cache_resource
def initialize_chatbot():
    """Initialize the advanced chatbot with cached resources."""
    try:
        llm = ChatMistralAI(
            model="mistral-large-latest",
            temperature=0.1,
            api_key=os.environ.get("MISTRALI_API_KEY"),
        )
        retriever = initialize_hybrid_retriever()
        reranker = ReRanker()
        hyde_chain = get_hyde_chain(llm)
        
        qa_prompt = PromptTemplate(
            template="Use the following context to answer the question. Be professional, empathetic, and concise. If the answer is not in the context, say you don't know.\n\nContext: {context}\nQuestion: {question}\nAnswer:",
            input_variables=["context", "question"]
        )
        qa_chain = create_stuff_documents_chain(llm, qa_prompt)
        
        return {"retriever": retriever, "reranker": reranker, "hyde_chain": hyde_chain, "qa_chain": qa_chain}
    except Exception as e:
        logger.error(f"Fatal error initializing chatbot: {e}", exc_info=True)
        st.error(f"Error initializing chatbot: {e}. Please check API keys and model configurations.")
        return None

# Core Bot Logic
def get_response(chatbot_components: Dict[str, Any], query: str) -> (str, List[Dict]):
    """Generates a response using intent classification and an advanced RAG pipeline."""
    try:
        #  Predict Intent
        intent = intent_classifier.predict(query)
        st.toast(f"Intent: **{intent.replace('_', ' ').title()}**", icon="🧠")

        # Handle Non-RAG Intents for quick responses
        if intent in ["greeting", "goodbye", "thanks"]:
            responses = {"greeting": "Hello! How can I help you with your medical questions today?",
                         "goodbye": "Goodbye! Stay healthy.", "thanks": "You're welcome!"}
            return responses[intent], []
        
        # Proceed with Advanced RAG for medical inquiries
        with st.spinner("Searching knowledge base and generating response..."):
            # Query Transformation (HyDE)
            hypothetical_doc = chatbot_components["hyde_chain"].invoke({"question": query})
            
            # Hybrid Retrieval
            retrieved_docs = chatbot_components["retriever"].invoke(hypothetical_doc)
            
            # Re-ranking for relevance
            reranked_docs = chatbot_components["reranker"].rerank(query, retrieved_docs, top_k=3)
            if not reranked_docs:
                return "I could not find relevant information for your query. Please try rephrasing it.", []

            # Final Answer Generation
            response = chatbot_components["qa_chain"].invoke({"context": reranked_docs, "question": query})
            source_documents = [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in reranked_docs]
            return response, source_documents

    except Exception as e:
        logger.error(f"Error during response generation: {e}", exc_info=True)
        return f"An error occurred while processing your request: {e}", []

def login_page():
    """Displays the login and registration forms using st.radio."""
    st.markdown('<h1 class="main-header">🏥 AI Medical Chatbot Login</h1>', unsafe_allow_html=True)

    form_choice = st.radio(
        "Select an option",
        ["Login", "Register"],
        horizontal=True,
        label_visibility="collapsed"  
    )

    # Display Login Form
    if form_choice == "Login":
        st.subheader("Login to Your Account")
        with st.form("login_form"):
            username = st.text_input("Username or Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")

            if submitted:
                try:
                    response = requests.post(
                        "http://127.0.0.1:8000/token",
                        data={"username": username, "password": password}
                    )
                    if response.status_code == 200:
                        token_data = response.json()
                        st.session_state['access_token'] = token_data['access_token']
                        st.session_state['logged_in'] = True
                        st.session_state['user_id'] = token_data['user_id']
                        st.session_state['username'] = username
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
                except Exception as e:
                    st.error(f"Failed to connect to backend: {e}")

    # Display Register Form 
    elif form_choice == "Register":
        st.subheader("Create a New Account")
        with st.form("register_form"):
            reg_username = st.text_input("Username", key="reg_user")
            reg_email = st.text_input("Email", key="reg_email")
            reg_password = st.text_input("Password", type="password", key="reg_pass")
            submitted = st.form_submit_button("Register")

            if submitted:
                try:
                    response = requests.post(
                        "http://127.0.0.1:8000/users/",
                        json={
                            "username": reg_username,
                            "email": reg_email,
                            "password": reg_password
                        }
                    )
                    if response.status_code == 200:
                        st.success("Account created successfully! Please switch to the Login tab to sign in.")
                    else:
                        st.error(f"Registration failed: {response.json().get('detail', 'Unknown error')}")
                except Exception as e:
                    st.error(f"Failed to connect to backend: {e}")

def chat_interface():
    if 'selected_session_id' not in st.session_state:
        st.session_state.selected_session_id = None
    
    if 'messages' not in st.session_state:
        if st.session_state.get("selected_session_id"):
            session_id = st.session_state.selected_session_id
            token = st.session_state.get('access_token')
            headers = {"Authorization": f"Bearer {token}"}
            response = requests.get(f"http://127.0.0.1:8000/sessions/{session_id}/messages", headers=headers)

            if response.status_code == 200:
                st.session_state.messages = response.json()
            else:
                st.error("Failed to load session history.")
                st.session_state.messages = []
        else:
            st.session_state.messages = []

    for message in st.session_state.messages:
        if "user_message" in message:
            with st.chat_message("user"):
                st.markdown(message["user_message"])
        elif "bot_response" in message:
            with st.chat_message("assistant"):
                st.markdown(message["bot_response"])
                if message.get("source_documents"):
                    with st.expander("View Sources"):
                        for i, source in enumerate(message["source_documents"]):
                            content = source.get('page_content', 'N/A')
                            st.write(f"**Source {i+1}:** {content[:250]}...")

    transcribed_text = "" 
    if prompt := st.chat_input("Ask a medical question..."):
        st.session_state.messages.append({"user_message": prompt})
        st.rerun()
    if st.session_state.messages and "bot_response" not in st.session_state.messages[-1]:
        last_user_message = st.session_state.messages[-1]["user_message"]

        token = st.session_state.get('access_token')
        headers = {"Authorization": f"Bearer {token}"}

        with st.spinner("Thinking..."):
            api_response = requests.post(
                "http://127.0.0.1:8000/chat/",
                json={"query": last_user_message, "session_id": st.session_state.get("selected_session_id")},
                headers=headers
            )
            if api_response.status_code == 200:
                data = api_response.json()
                st.session_state.selected_session_id = data.get('session_id')
                st.session_state.messages.append({'bot_response': data['response'], 'source_documents': data['sources']})
                st.rerun()
            else:
                st.error(f"Error from backend: {api_response.text}")
            
def summarization_page():
    """Page for summarizing uploaded PDF medical reports."""
    st.header("📄 Medical Report Summarizer")
    st.info("Upload a PDF medical report to get a concise AI-generated summary.")

    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    if uploaded_file:
        with st.spinner('Analyzing document...'):
            extracted_text = extract_text_from_pdf(uploaded_file)
            if "Could not read" in extracted_text or not extracted_text.strip():
                st.error("Failed to extract text. The PDF might be image-based or corrupted.")
                return

            summary = get_huggingface_summary(extracted_text)

        st.subheader("✨ Generated Summary")
        if "ERROR" in summary:
            st.error(summary)
        else:
            st.success(summary)
            if st.button("💾 Save Summary to a New Session"):
                session_name = f"Summary of {uploaded_file.name}"
                new_session = session_manager.create_session(st.session_state.user_id, session_name)
                if new_session:
                    session_manager.save_message(new_session['id'], f"Document '{uploaded_file.name}' summarized.", summary)
                    st.success(f"Summary saved as session: '{session_name}'")
                else:
                    st.error("Failed to save summary.")

def session_history_page():
    """Displays and manages user's past chat sessions."""
    st.header("📚 Chat Session History")
    
    token = st.session_state.get('access_token')
    headers = {"Authorization": f"Bearer {token}"}
    
    try:
        response = requests.get("http://127.0.0.1:8000/users/sessions", headers=headers)
        if response.status_code == 200:
            sessions = response.json()
        else:
            st.error("Failed to load sessions")
            return
    except Exception as e:
        st.error(f"Error loading sessions: {e}")
        return
    
    if not sessions:
        st.info("No chat sessions found. Start a new conversation!")
        return

    for session in sessions:
        session_id = session['id']
        with st.container(border=True):
            cols = st.columns([4, 1, 1, 1])
            
            # Parse datetime string to display properly
            updated_at = session.get('updated_at', '')
            if updated_at:
                from datetime import datetime
                try:
                    # Handle both datetime object and string formats
                    if isinstance(updated_at, str):
                        dt = datetime.fromisoformat(updated_at.replace('Z', '+00:00'))
                        updated_display = dt.strftime('%Y-%m-%d %H:%M')
                    else:
                        updated_display = updated_at.strftime('%Y-%m-%d %H:%M')
                except:
                    updated_display = str(updated_at)[:16]
            else:
                updated_display = "Unknown"
            
            cols[0].markdown(f"**{session['session_name']}**<br><small>Last updated: {updated_display}</small>", unsafe_allow_html=True)
            
            if cols[1].button("💬 Open", key=f"open_{session_id}"):
                st.session_state.page = "chat"
                st.session_state.selected_session_id = session_id
                if 'messages' in st.session_state: 
                    del st.session_state.messages
                st.rerun()
            
            if cols[2].button("📄 Export", key=f"export_{session_id}"):
                try:
                    # Fetch messages for this session
                    msg_response = requests.get(
                        f"http://127.0.0.1:8000/sessions/{session_id}/messages",
                        headers=headers
                    )
                    if msg_response.status_code == 200:
                        messages = msg_response.json()
                        
                        # Get current user data
                        user_response = requests.get("http://127.0.0.1:8000/users/me", headers=headers)
                        if user_response.status_code == 200:
                            user_data = user_response.json()
                            
                            pdf_bytes = generate_session_pdf(user_data, session, messages, include_sources=True)
                            
                            st.download_button(
                                label="⬇️ Download PDF",
                                data=pdf_bytes,
                                file_name=f"session_{session['session_name'][:30]}.pdf",
                                mime="application/pdf",
                                key=f"download_{session_id}"
                            )
                        else:
                            st.error("Failed to load user data")
                    else:
                        st.error("Failed to load messages")
                except Exception as e:
                    st.error(f"Export failed: {e}")
            
            if cols[3].button("🗑️ Delete", key=f"delete_{session_id}"):
                try:
                    del_response = requests.delete(
                        f"http://127.0.0.1:8000/sessions/{session_id}",
                        headers=headers
                    )
                    if del_response.status_code == 200:
                        st.toast("Session deleted!", icon="✅")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("Failed to delete session")
                except Exception as e:
                    st.error(f"Delete failed: {e}")

def user_profile_page():
    """Displays and manages the user's profile, preferences, and medical data."""
    st.header("👤 User Profile & Preferences")
    user_id = st.session_state['user_id']

    try:
        token = st.session_state.get('access_token')
        headers = {"Authorization": f"Bearer {token}"}
        
        # Call the new backend endpoint to get user data
        response = requests.get("http://127.0.0.1:8000/users/me", headers=headers)
        
        if response.status_code == 200:
            user_data = response.json()
            medical_data = {} 
        else:
            st.error("Could not load user data. Please try again later.")
            return

    except Exception as e:
        st.error(f"An error occurred while fetching your data: {e}")
        return

    col1, col2 = st.columns([2, 1])

    # Forms for updating data 
    with col1:
        # Form for Personal Info and Preferences 
        with st.form("profile_form"):
            st.subheader("Personal Information & Preferences")

            # Decrypt and display personal info
            first_name = decrypt_data(user_data.get('first_name', ''))
            last_name = decrypt_data(user_data.get('last_name', ''))
            st.text_input("First Name", value=first_name, disabled=True, help="Updating personal info is not yet supported.")
            st.text_input("Last Name", value=last_name, disabled=True)

            # Preferences
            st.markdown("---")
            language = st.selectbox("Language Preference", ["en", "es", "fr"], index=0)
            font_size = st.selectbox("Font Size", ["small", "medium", "large"], index=1)
            high_contrast = st.checkbox("High Contrast Mode", value=user_data.get('accessibility_high_contrast', False))

            if st.form_submit_button("Update Preferences", use_container_width=True):
                prefs_to_update = {
                    'language_preference': language,
                    'accessibility_font_size': font_size,
                    'accessibility_high_contrast': high_contrast
                }
                if user_manager.update_user_preferences(user_id, prefs_to_update):
                    st.success("Preferences updated successfully!")
                    time.sleep(1); st.rerun()
                else:
                    st.error("Failed to update preferences.")

        # Form for Medical Information
        with st.form("medical_form"):
            st.subheader("Medical Information")
            st.info("This data is encrypted and helps personalize your experience.")
            
            conditions = st.text_area("Medical Conditions (one per line)", value="\n".join(medical_data.get('medical_conditions', [])), height=100)
            medications = st.text_area("Current Medications (one per line)", value="\n".join(medical_data.get('medications', [])), height=100)
            allergies = st.text_area("Known Allergies (one per line)", value="\n".join(medical_data.get('allergies', [])), height=100)

            if st.form_submit_button("Update Medical Information", use_container_width=True):
                medical_update = {
                    'medical_conditions': [c.strip() for c in conditions.split('\n') if c.strip()],
                    'medications': [m.strip() for m in medications.split('\n') if m.strip()],
                    'allergies': [a.strip() for a in allergies.split('\n') if a.strip()],
                }
                if user_manager.update_medical_profile(user_id, medical_update):
                    st.success("Medical information updated successfully!")
                    time.sleep(1); st.rerun()
                else:
                    st.error("Failed to update medical information.")

    # Stats and Data Export 
    with col2:
        st.subheader("Account Statistics")
        with st.container(border=True):
            sessions = session_manager.get_user_sessions(user_id)
            st.metric("Total Chat Sessions", len(sessions))
            st.metric("Account Created", user_data['created_at'][:10])
            if user_data['last_login']:
                st.metric("Last Login", user_data['last_login'][:10])

        st.subheader("Data Export")
        with st.container(border=True):
            st.write("Download a summary of your account and session history.")
            if st.button("📄 Generate & Download Report", use_container_width=True):
                try:
                    pdf_bytes = generate_user_summary_pdf(user_data, sessions)
                    st.download_button(
                        label="📥 Click to Download PDF",
                        data=pdf_bytes,
                        file_name=f"user_summary_{user_data['username']}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Failed to generate PDF: {e}")
                    logger.error(f"PDF generation failed for user {user_id}: {e}")

def main():
    """Main application function."""
    if not init_database():
        st.error("FATAL: Database initialization failed. The application cannot start."); return

    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.get('logged_in', False):
        login_page(); return

    required_keys = ['user_id', 'username', 'access_token']
    if not all(key in st.session_state for key in required_keys):
        st.warning("Your session has expired or is invalid. Please log in again.")
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        time.sleep(2)
        st.rerun()
        return

    st.markdown('<h1 class="main-header">🏥 AI Medical Chatbot</h1>', unsafe_allow_html=True)
    st.markdown('<div class="warning-box"><strong>⚠️ Medical Disclaimer:</strong> This AI is for informational purposes only. Always consult a qualified healthcare professional for medical advice.</div>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.header(f"👋 Welcome, {st.session_state.username}")
        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.page = "chat"
            st.session_state.selected_session_id = None
            if 'messages' in st.session_state: del st.session_state.messages
            st.rerun()
            
        page_options = {"💬 Chat": "chat", "📄 Summarizer": "summarizer", "📚 History": "history", "👤 Profile": "profile"}
        selection = st.radio("Navigation", options=page_options.keys(), horizontal=True)
        st.session_state.page = page_options[selection]
        st.markdown("---")
        
        st.header("💡 Sample Questions")
        sample_questions = ["What are the symptoms of diabetes?", "How is hypertension treated?"]
        for q in sample_questions:
            if st.button(q, use_container_width=True):
                st.session_state.page = "chat"
                st.session_state.messages = [{"user_message": q}]
                st.rerun()
        
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            for key in list(st.session_state.keys()): del st.session_state[key]
            st.rerun()

    page = st.session_state.get("page", "chat")
    if page == "chat": chat_interface()
    elif page == "summarizer": summarization_page()
    elif page == "history": session_history_page()
    elif page == "profile": user_profile_page()

if __name__ == "__main__":
    main()