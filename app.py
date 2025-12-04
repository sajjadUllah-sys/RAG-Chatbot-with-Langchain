import streamlit as st
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: column;
    }
    .user-message {
        background-color: #000000;
    }
    .bot-message {
        background-color: #000000;
    }
    </style>
    """, unsafe_allow_html=True)


def extract_text_from_pdfs(pdf_files):
    """Extract text from uploaded PDF files"""
    text = ""
    for pdf in pdf_files:
        try:
            pdf_reader = PdfReader(pdf)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
        except Exception as e:
            st.error(f"Error reading {pdf.name}: {str(e)}")
    return text


def create_text_chunks(text):
    """Split text into manageable chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    return chunks


def create_vector_store(text_chunks):
    """Create FAISS vector store from text chunks"""
    # Using HuggingFace embeddings (free and works offline)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Create FAISS vector store
    vector_store = FAISS.from_texts(
        texts=text_chunks,
        embedding=embeddings
    )
    return vector_store


def create_conversational_chain(vector_store):
    """Create conversational retrieval chain"""
    # Initialize Groq LLM
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.7,
        groq_api_key=os.getenv("GROQ_API_KEY")
    )
    
    # Create memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    
    # Create custom prompt template
    prompt_template = """You are a helpful AI assistant that answers questions based on the provided PDF documents.
    Use the following context to answer the question. If you don't know the answer based on the context, say so.
    
    Context: {context}
    
    Chat History: {chat_history}
    
    Question: {question}
    
    Answer: """
    
    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "chat_history", "question"]
    )
    
    # Create conversational chain
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        ),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PROMPT}
    )
    
    return chain


def display_chat_message(role, content):
    """Display a chat message with proper styling"""
    css_class = "user-message" if role == "user" else "bot-message"
    icon = "🧑" if role == "user" else "🤖"
    
    st.markdown(f"""
        <div class="chat-message {css_class}">
            <div><strong>{icon} {role.capitalize()}</strong></div>
            <div style="margin-top: 0.5rem;">{content}</div>
        </div>
    """, unsafe_allow_html=True)


def main():
    st.title("📚 PDF Chatbot with LangChain & Groq")
    st.markdown("Upload your PDF documents and ask questions about their content!")
    
    # Initialize session state
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "processed" not in st.session_state:
        st.session_state.processed = False
    
    # Sidebar for PDF upload
    with st.sidebar:
        st.header("📁 Upload PDFs")
        pdf_files = st.file_uploader(
            "Upload your PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload one or more PDF files to chat with"
        )
        
        if st.button("Process Documents"):
            if not pdf_files:
                st.warning("Please upload at least one PDF file.")
            else:
                with st.spinner("Processing PDFs..."):
                    try:
                        # Extract text
                        raw_text = extract_text_from_pdfs(pdf_files)
                        
                        if not raw_text.strip():
                            st.error("No text could be extracted from the PDFs.")
                            return
                        
                        # Create chunks
                        text_chunks = create_text_chunks(raw_text)
                        st.info(f"Created {len(text_chunks)} text chunks")
                        
                        # Create vector store
                        vector_store = create_vector_store(text_chunks)
                        st.success("Vector store created successfully!")
                        
                        # Create conversational chain
                        st.session_state.conversation = create_conversational_chain(vector_store)
                        st.session_state.processed = True
                        st.session_state.chat_history = []
                        
                        st.success("✅ Documents processed! You can now ask questions.")
                        
                    except Exception as e:
                        st.error(f"Error processing documents: {str(e)}")
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        This chatbot uses:
        - **LangChain** for orchestration
        - **Groq** (Llama 3.3) for LLM
        - **FAISS** for vector storage
        - **HuggingFace** for embeddings
        """)
        
        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    # Main chat interface
    if not st.session_state.processed:
        st.info("👈 Please upload and process PDF documents from the sidebar to start chatting.")
    else:
        # Display chat history
        for message in st.session_state.chat_history:
            display_chat_message(message["role"], message["content"])
        
        # User input
        user_question = st.chat_input("Ask a question about your documents...")
        
        if user_question:
            # Add user message to chat history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_question
            })
            
            # Display user message
            display_chat_message("user", user_question)
            
            # Get response
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.conversation({
                        "question": user_question
                    })
                    
                    answer = response["answer"]
                    
                    # Add assistant response to chat history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })
                    
                    # Display assistant message
                    display_chat_message("assistant", answer)
                    
                    # Display source documents in expander
                    if "source_documents" in response and response["source_documents"]:
                        with st.expander("📄 View Source Documents"):
                            for i, doc in enumerate(response["source_documents"], 1):
                                st.markdown(f"**Source {i}:**")
                                st.text(doc.page_content[:300] + "...")
                                st.markdown("---")
                    
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")


if __name__ == "__main__":
    main()