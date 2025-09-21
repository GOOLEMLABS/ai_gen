# chatbot.py

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# Carga las variables de entorno de tu archivo .env
load_dotenv()

# --- Configuración ---
COLLECTION_NAME = "documentos_pdf_collection"

# 1. Conexión a la base de datos vectorial de Qdrant
# Asegúrate de usar la misma configuración que en ingest.py
client = QdrantClient(url="http://localhost:6333")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings
)

# 2. Inicializar el LLM de OpenAI (ChatGPT)
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 3. Crear la cadena RAG con LCEL
prompt = ChatPromptTemplate.from_messages([
    ("system", "Eres un asistente de IA experto en los documentos proporcionados. Responde a las preguntas basándote únicamente en el contexto siguiente. Si la información no está, dí que no la tienes."),
    ("human", "{input}\n\nContexto: {context}")
])

retriever = vector_store.as_retriever()
document_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, document_chain)

# 4. Bucle de chat interactivo
print("¡Asistente de documentos listo! Escribe tus preguntas sobre el contenido de los PDFs. Escribe 'salir' para terminar.")
while True:
    user_input = input("\n> ")
    if user_input.lower() == "salir":
        break
    
    # Invocar la cadena RAG con la pregunta del usuario
    response = rag_chain.invoke({"input": user_input})
    
    print("\nAsistente:", response['answer'])
