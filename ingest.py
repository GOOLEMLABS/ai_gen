# ingest.py

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# --- Carga variables de entorno ---
load_dotenv()

# --- Configuración ---
PDF_DIRECTORY = "./documentos_pdf"
COLLECTION_NAME = "documentos_pdf_collection"
QDRANT_URL = "http://localhost:6333"  # Qdrant corriendo en Docker local

# --- Inicializar embeddings ---
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# --- 1. Cargar documentos del directorio ---
print("Paso 1: Cargando documentos del directorio...")
loader = PyPDFDirectoryLoader(PDF_DIRECTORY)
documents = loader.load()
print(f"{len(documents)} documentos PDF cargados.")

# --- 2. Dividir documentos en fragmentos ---
print("Paso 2: Dividiendo documentos en fragmentos...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents_chunks = text_splitter.split_documents(documents)
print(f"{len(documents_chunks)} fragmentos generados.")

# --- 3. Crear vector store y subir documentos a Qdrant ---
print("Paso 3: Subiendo fragmentos a Qdrant...")
vector_store = QdrantVectorStore.from_documents(
    documents=documents_chunks,
    embedding=embeddings,
    collection_name=COLLECTION_NAME,
    url=QDRANT_URL,
    #force_recreate_collection=True
)

print(f"\n--- Proceso completado: {len(documents_chunks)} fragmentos cargados en Qdrant. ---")
