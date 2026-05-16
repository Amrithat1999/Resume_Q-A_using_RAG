import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain


# UI CONFIG
st.set_page_config(page_title="Resume QA Chatbot", layout="centered")
st.title("📄 Resume QA Chatbot")

# SESSION STATE (for chat memory)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# UPLOAD PDF
uploaded_file = st.file_uploader("Upload Resume PDF", type="pdf")

if uploaded_file is not None:
    # Save file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name
    st.success("Resume Uploaded Successfully ✅")

    # LOAD PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # SPLIT TEXT
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)

    # EMBEDDINGS + VECTOR DB
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2" )
    db = Chroma.from_documents(
        docs,
        embedding=embedding_model)

    retriever = db.as_retriever(search_kwargs={"k": 3})
    # LLM (Ollama)
    llm = ChatOllama(
        model="llama3",
        temperature=0
    )
    # PROMPT
    prompt = ChatPromptTemplate.from_template("""
    Answer the question only using the context below.

    <context>
    {context}
    </context>

    Question: {input}
    """)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    # CHAT DISPLAY (history)
    st.subheader("💬 Chat")
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    # INPUT BOX (THIS FIXES YOUR ISSUE)
    user_query = st.chat_input("Ask a question about resume...")
    if user_query:
        # show user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query
        })
        with st.chat_message("user"):
            st.write(user_query)
        response = retrieval_chain.invoke({
            "input": user_query
        })
        answer = response["answer"]
        # show assistant message
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })
        with st.chat_message("assistant"):
            st.write(answer)