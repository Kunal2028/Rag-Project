from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
import os
from dotenv import load_dotenv
import warnings

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Load environment variables
load_dotenv()

# Initialize Mistral AI embeddings
embeddings = MistralAIEmbeddings(
    model="mistral-embed",
    api_key=os.getenv("MISTRAL_API_KEY")
)

# Initialize Chroma vector store
vector_store = Chroma(
    collection_name="documents",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

def add_documents(file_path: str):
    """Load documents and add them to the vector store"""
    # Load the document
    loader = TextLoader(file_path)
    documents = loader.load()
    
    # Split documents into chunks
    text_splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)
    
    # Add to vector store
    vector_store.add_documents(docs)
    print(f"Added {len(docs)} document chunks to the vector store")

def search_documents(query: str, k: int = 3):
    """Search for similar documents"""
    results = vector_store.similarity_search(query, k=k)
    return results

def get_relevant_docs(query: str):
    """Get relevant documents for a query"""
    docs = search_documents(query)
    for i, doc in enumerate(docs, 1):
        print(f"\n--- Document {i} ---")
        print(f"Content: {doc.page_content}")
        print(f"Source: {doc.metadata}")

# Example usage

