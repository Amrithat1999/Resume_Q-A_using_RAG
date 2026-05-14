from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.chat_models import ChatOllama

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

# Load PDF
loader = PyPDFLoader("AMRITHA-T-AI.pdf")
documents = loader.load()
# print(f"Total length of loaded text: {len(documents[0].page_content)}")  # Print total length of the loaded text
# print(f"Loaded {len(documents)} documents.")
# print(documents[0].page_content[:200])  # Print first 200 characters of the first document

# Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = text_splitter.split_documents(documents)
# print(f"Split into {len(docs)} chunks.")
# print(docs[0].page_content[:200])  # Print first 200 characters of

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
# print("Embedding model loaded.")
# print(f"Embedding model details: {embedding_model}")

# Vector DB
db = Chroma.from_documents(
    docs,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

# # Retriever
retriever = db.as_retriever(search_kwargs={"k": 3})
# print("Retriever created.")
# print(f"Retriever type: {type(retriever)}")
# print(f"Retriever details: {retriever}")
# print(db.get()["metadatas"][:2])  # Print metadata of the first 2 documents in the vector store

# Ollama model
llm = ChatOllama(
    model="llama3",
    temperature=0.5
)

# # Prompt
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the provided context.

<context>
{context}
</context>

# Question: {input}
# """)


# Document chain
document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

# print("Document chain created.")
# print(f"Document chain type: {type(document_chain)}")
# print(f"Document chain details: {document_chain}")

# Retrieval chain
retrieval_chain = create_retrieval_chain(
    retriever,
    document_chain
)

# print("Retrieval chain created.")
# print(f"Retrieval chain type: {type(retrieval_chain)}")
# print(f"Retrieval chain details: {retrieval_chain}")

# Chat loop
while True:
    query = input("\nAsk Question: ")

    if query.lower() == "exit":
        break

    response = retrieval_chain.invoke({
        "input": query
    })

    print("\nAnswer:\n")
    print(response["answer"])