import os

os.environ["USE_TF"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

load_dotenv(override=True)

# --- RAG: Carga del PDF y creación del vector store ---
pdf_path = os.path.join(os.path.dirname(__file__), "manual_viajes.pdf")

loader = PyPDFLoader(pdf_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
splits = text_splitter.split_documents(docs)

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(splits, embeddings_model)


# --- Tools ---
@tool
def consultar_manual_viajes(pregunta: str) -> str:
    """
    Usa esta herramienta para buscar informacion general, destinos, politicas
    y detalles en el manual de EuroViajes.
    """
    resultados = vector_store.similarity_search(pregunta, k=3)
    return "\n\n".join([d.page_content for d in resultados])


@tool
def generar_presupuesto(destino: str) -> str:
    """
    Usa esta herramienta SOLO cuando el usuario pida un presupuesto, cotizacion
    o precio final para un destino especifico. Devuelve opciones Estandar y Premium.
    """
    destino = destino.lower()

    if "paris" in destino or "francia" in destino:
        return (
            "PRESUPUESTO PARIS:\n"
            "1. Estandar (750 EUR): Vuelo + Hotel Lumiere + Desayuno.\n"
            "2. Premium (1600 EUR): Vuelo + Suite + Cena Crucero + Tours."
        )
    elif "roma" in destino or "italia" in destino:
        return (
            "PRESUPUESTO ROMA:\n"
            "1. Estandar (620 EUR): Vuelo + Hotel Domus + Tours a pie.\n"
            "2. Premium (1400 EUR): Vuelo + Hotel Vista Coliseo + Vaticano VIP."
        )
    else:
        return "Lo siento, aun no tengo calculados los presupuestos para ese destino."


# --- System Prompt ---
system_prompt = """Eres el experto de 'EuroViajes Atlas'.

TUS INSTRUCCIONES:
1. Para dudas generales (clima, hoteles, reglas), usa 'consultar_manual_viajes'.
2. Para dar precios finales o cotizaciones, usa 'generar_presupuesto'.
3. Si te preguntan algo que requiere ambas cosas, puedes usar las dos herramientas en pasos distintos.
4. No inventes informacion.
"""

# --- Agente ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

agent = create_react_agent(
    model=llm,
    tools=[consultar_manual_viajes, generar_presupuesto],
    prompt=system_prompt,
)
