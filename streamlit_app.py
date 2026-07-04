from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_community.vectorstores import FAISS 
from langchain.chains import RetrievalQA
from pypdf import PdfReader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.schema import Document
import streamlit as st
import tempfile
import numpy as np
import logging

load_dotenv()

class ScriptRunContextFilter(logging.Filter):
    def filter(self, record):
        return "missing ScriptRunContext" not in record.getMessage()
logger = logging.getLogger("streamlit")
logger.addFilter(ScriptRunContextFilter())


# --- Page Configuration ---
st.set_page_config(
    page_title="PDF Q&A RAG Pipeline",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Complete PDF Q&A RAG Pipeline")
st.markdown("""
This app completes the entire Retrieval-Augmented Generation (RAG) system using LCEL Runnables.
The model strictly adheres to the provided source context, capping answers at a 150-word maximum.
""")

st.write("---")

# Initialize session state variables
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("📁 Document Upload")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    
    st.write("---")
    st.header("⚙️ Settings")
    chunk_size = st.slider("Chunk Size", min_value=200, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk Overlap", min_value=0, max_value=500, value=200, step=50)

# --- PDF Processing & Indexing Pipeline ---
if uploaded_file:
    pipeline_signature = f"{uploaded_file.name}_{chunk_size}_{chunk_overlap}"
    
    if st.session_state.get("last_signature") != pipeline_signature:
        with st.status("Running Indexing Pipeline...", expanded=True) as status:
            try:
                # 1. Text Extraction
                status.write("Parsing PDF file...")
                reader = PdfReader(uploaded_file)
                raw_text = "".join([page.extract_text() or "" for page in reader.pages])
                
                # 2. Text Chunking
                status.write("Splitting text into overlapping chunks...")
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    length_function=len
                )
                docs = text_splitter.create_documents([raw_text])
                st.session_state.chunks = [doc.page_content for doc in docs]
                
                # 3. Create Embeddings & Store in FAISS
                status.write("Generating OpenAI Embeddings & building FAISS index...")
                embeddings = OpenAIEmbeddings()
                vector_db = FAISS.from_documents(docs, embeddings)
                
                # Save to session state
                st.session_state.vector_store = vector_db
                st.session_state.last_signature = pipeline_signature
                
                status.update(label="Pipeline processing complete!", state="complete", expanded=False)
                st.success("Vector Store successfully built!")
                
            except Exception as e:
                status.update(label="Pipeline failed", state="error")
                st.error(f"Error: {e}")
                st.session_state.vector_store = None
                st.session_state.chunks = []
                
else:
    st.session_state.vector_store = None
    st.session_state.chunks = []
    st.session_state.last_signature = None


# --- Main Interface ---

user_question = st.text_input(
    "Ask a question about your PDF:",
    placeholder="What does the document say about...",
    disabled=st.session_state.vector_store is None
)

st.write("### Results View")
col1, col2 = st.columns(2)

# --- Initialize Core LCEL Chain ---
if user_question and st.session_state.vector_store:
    with st.spinner("Generating answer..."):
        
        # 1. Initialize ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        # 2. Create the strict System Prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "You are a helpful assistant. Answer the user's question using ONLY the provided context below. "
             "If the information is not available in the context, reply exactly with: \"I don't know\". "
             "Your response must be brief and limited to a maximum of 150 words.\n\n"
             "Context:\n{context}"),
            ("human", "{question}")
        ])
        
        # 3. Configure the retriever (k=3)
        retriever = st.session_state.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )
        
        # Helper function to format list of documents into a single block of text
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        # 4. Construct the LCEL Pipeline using the required components:
        
        # Step A: Use RunnableParallel to run retrieval alongside keeping the raw question
        setup_and_retrieval = RunnableParallel(
            retrieved_docs=retriever,
            question=RunnablePassthrough()
        )
        
        # Step B: Transform documents into a combined string using a custom RunnableLambda
        context_formatting = {
            "context": RunnableLambda(lambda x: format_docs(x["retrieved_docs"])),
            "question": RunnableLambda(lambda x: x["question"])
        }
        
        # Final Execution Chain
        full_chain = (
            setup_and_retrieval 
            | context_formatting 
            | prompt 
            | llm 
            | StrOutputParser()
        )
        
        # To display source docs explicitly in the UI, execute retrieval step first
        retrieval_data = setup_and_retrieval.invoke(user_question)
        
        # Stream or invoke the remaining elements of the chain
        generated_answer = (context_formatting | prompt | llm | StrOutputParser()).invoke(retrieval_data)
        
        # Format source text text area
        formatted_sources = []
        for index, doc in enumerate(retrieval_data["retrieved_docs"]):
            formatted_sources.append(f"[Source Chunk #{index + 1}]:\n{doc.page_content}")
        retrieved_chunks_text = "\n\n" + "─" * 40 + "\n\n".join(formatted_sources)

else:
    generated_answer = "The generated answer will appear here once you type a question."
    retrieved_chunks_text = "No query submitted yet. Relevant chunks will be displayed here."

# --- Populating text areas ---
with col1:
    st.subheader("Answer")
    st.text_area(
        label="Generated Response",
        value=generated_answer,
        height=400,
        disabled=True,
        label_visibility="collapsed"
    )

with col2:
    st.subheader("Source Text ($k=3$)")
    st.text_area(
        label="Context/Source Text",
        value=retrieved_chunks_text,
        height=400,
        disabled=True,
        label_visibility="collapsed"
    )