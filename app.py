import os
import shutil
import warnings
import streamlit as st

from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

warnings.filterwarnings("ignore")
load_dotenv()

# =========================
# CONFIG
# =========================
BASE_DB_DIR = "chroma_db"

st.set_page_config(page_title="Multi-Book RAG", layout="wide")
st.title("📚 Multi-Book RAG Chatbot (Pro Version)")

# =========================
# SESSION STATE
# =========================
if "books" not in st.session_state:
    st.session_state.books = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

# =========================
# LOAD LLM + EMBEDDINGS
# =========================
llm = ChatMistralAI(model="mistral-small-2506")
embeddings = MistralAIEmbeddings(model="mistral-embed")

# =========================
# SIDEBAR - UPLOAD BOOK
# =========================
st.sidebar.header("📤 Upload New Book")

uploaded_file = st.sidebar.file_uploader("Upload PDF", type="pdf")

def get_book_name(file):
    return file.name.replace(".pdf", "")

if uploaded_file:
    book_name = get_book_name(uploaded_file)

    book_path = os.path.join(BASE_DB_DIR, book_name)

    os.makedirs("temp", exist_ok=True)
    temp_path = os.path.join("temp", uploaded_file.name)

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load PDF
    loader = PyPDFLoader(temp_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(docs)

    # Create DB per book
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=book_path
    )

    if book_name not in st.session_state.books:
        st.session_state.books.append(book_name)

    st.success(f"📚 Book '{book_name}' added!")

# =========================
# BOOK SELECTOR
# =========================
if len(st.session_state.books) == 0:
    st.info("Upload a book to start")
    st.stop()

selected_book = st.selectbox("📂 Select Book", st.session_state.books)

db_path = os.path.join(BASE_DB_DIR, selected_book)

vectorstore = Chroma(
    persist_directory=db_path,
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
)

# =========================
# INIT CHAT HISTORY PER BOOK
# =========================
if selected_book not in st.session_state.chat_history:
    st.session_state.chat_history[selected_book] = []

# =========================
# CHAT DISPLAY (ChatGPT style)
# =========================
st.subheader(f"💬 Chat - {selected_book}")

for role, msg in st.session_state.chat_history[selected_book]:
    with st.chat_message(role):
        st.write(msg)

# =========================
# INPUT BOX (ChatGPT UI)
# =========================
query = st.chat_input("Ask something from the book...")

# =========================
# PROMPT
# =========================
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Use ONLY context. "
     "If not found, say 'Not in document'."),
    ("human",
     "Context:\n{context}\n\nQuestion:\n{question}")
])

# =========================
# STREAMING RESPONSE
# =========================
if query:

    docs = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in docs])

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Save user message
    st.session_state.chat_history[selected_book].append(("user", query))

    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        # Streaming (simulated token stream)
        for chunk in llm.stream(final_prompt):
            if chunk.content:
                full_response += chunk.content
                response_placeholder.write(full_response)

    # Save assistant message
    st.session_state.chat_history[selected_book].append(
        ("assistant", full_response)
    )