from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders.base_o365 import CHUNK_SIZE
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore

load_dotenv()

file_path = "/Users/maurya/code/genai-udemy/rag/data/buisness-law.pdf"

loader = PyPDFLoader(file_path)

docs = loader.load()

spliter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 400
)

chunks = spliter.split_documents(documents=docs)

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large",
)

vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embedding_model,
    url="http://localhost:6333",
    collection_name="buissness_law"
)

print("Indexing of docs done")