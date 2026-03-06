from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

# 1. Definimos la herramienta
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

# 2. Definimos el Modelo
# Asegúrate de tener tu .env cargado o la variable de entorno lista
model = ChatOpenAI(model="gpt-4o-mini")

# 3. Creamos el Agente
# Esto crea un grafo compilado que langgraph.json SÍ entiende
agent = create_react_agent(
    model,
    tools=[get_weather],
    prompt="You are a helpful assistant",
)