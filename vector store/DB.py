from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv
import os


load_dotenv()


if not os.getenv("MISTRAL_API_KEY"):
    raise ValueError("MISTRAL_API_KEY not found in .env file")

docs = [
    Document(page_content="Python is widely used in AI.", metadata={"source": "AI_Book"}),
    Document(page_content="Pandas is used for data analysis in Python.", metadata={"source": "DataScience_Book"})
]

# Embedding model
embeddings_model = MistralAIEmbeddings(model="mistral-embed")

# Create vector store
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings_model,
    persist_directory="chroma_db"
)


vectorstore.similarity_search("what is used for data analysis?")
