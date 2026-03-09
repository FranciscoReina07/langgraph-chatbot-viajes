# EuroViajes Atlas - Chatbot de Viajes con LangGraph y RAG

Agente conversacional inteligente para la agencia de viajes **EuroViajes Atlas**, construido con **LangGraph**, **LangChain** y **RAG** (Retrieval-Augmented Generation). El chatbot consulta un manual de viajes en PDF para responder preguntas sobre destinos, políticas y paquetes turísticos, y genera presupuestos personalizados.

---

## Arquitectura

```
                        ┌──────────────────┐
                        │   Usuario/Chat   │
                        └────────┬─────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │   LangGraph ReAct Agent      │
                  │   (GPT-4o-mini + MemorySaver)│
                  └──────┬──────────────┬────────┘
                         │              │
              ┌──────────▼──┐    ┌──────▼───────────┐
              │ consultar_  │    │ generar_          │
              │ manual_     │    │ presupuesto       │
              │ viajes      │    │ (París / Roma)    │
              └──────┬──────┘    └──────────────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │  FAISS Vector Store  │
          │  (OpenAI Embeddings) │
          └──────────┬───────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │  manual_viajes.pdf   │
          │  (PyPDF + Chunking)  │
          └──────────────────────┘
```

**Flujo:**

1. El usuario envía una pregunta al agente.
2. El agente decide qué herramienta usar según la intención:
   - **`consultar_manual_viajes`** — busca información en el manual mediante similitud semántica (RAG).
   - **`generar_presupuesto`** — devuelve cotizaciones Estándar y Premium para destinos configurados.
3. La respuesta se genera combinando el contexto recuperado con el LLM.
4. **MemorySaver** mantiene el historial por hilo de conversación.

---

## Tecnologías

| Componente              | Tecnología                                             |
| ----------------------- | ------------------------------------------------------ |
| Orquestación del agente | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM                     | OpenAI GPT-4o-mini                                     |
| Embeddings              | OpenAI `text-embedding-3-small`                        |
| Vector Store            | FAISS (CPU)                                            |
| Carga de documentos     | PyPDFLoader + RecursiveCharacterTextSplitter           |
| Framework LLM           | [LangChain](https://github.com/langchain-ai/langchain) |
| Memoria conversacional  | LangGraph MemorySaver                                  |
| Entorno                 | Python 3.11+                                           |

---

## Estructura del proyecto

```
langgraph-chatbot-viajes/
├── agente_viajes_RAG_LangGraph.ipynb   # Notebook principal con el agente completo
├── main.py                             # Entry point para LangGraph Studio / CLI
├── agent.py                            # Script alternativo del agente (ejecución directa)
├── langgraph.json                      # Configuración de LangGraph
├── requirements.txt                    # Dependencias del proyecto
├── .env.example                        # Template de variables de entorno
├── manual_viajes.pdf                   # Manual de EuroViajes (documento RAG)
├── .env                                # Variables de entorno (no versionado)
├── .gitignore
└── README.md
```

---

## Requisitos previos

- **Python 3.11** o superior
- Una **API Key de OpenAI** con acceso a GPT-4o-mini y embeddings
- El archivo `manual_viajes.pdf` en la raíz del proyecto

---

## Instalación

1. **Clonar el repositorio**

```bash
git clone https://github.com/<tu-usuario>/langgraph-chatbot-viajes.git
cd langgraph-chatbot-viajes
```

2. **Crear y activar un entorno virtual**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

3. **Instalar dependencias**

```bash
pip install -r requirements.txt
```

4. **Configurar variables de entorno**

Copia el template y agrega tu API key:

```bash
cp .env.example .env
```

Edita `.env` y reemplaza con tu clave real:

```
OPENAI_API_KEY=sk-tu-api-key-aqui
```

5. **Agregar el manual de viajes**

Coloca el archivo `manual_viajes.pdf` en la raíz del proyecto. Este documento alimenta la base de conocimiento del agente.

---

## Uso

### Opción 1: Notebook interactivo (recomendado)

Abre `agente_viajes_RAG_LangGraph.ipynb` en Jupyter o VS Code y ejecuta las celdas secuencialmente. El notebook incluye:

- Carga y chunking del PDF
- Creación del vector store con FAISS
- Definición de herramientas (consulta RAG + presupuestos)
- Configuración del agente con memoria
- Ejemplos de conversación

```python
chatear("Quiero ir a Roma. ¿Qué incluye el paquete?", thread_id="cliente_01")
chatear("Generame una cotización estándar y premium.", thread_id="cliente_01")
```

### Opción 2: LangGraph Studio / CLI

```bash
pip install -U "langgraph-cli[inmem]"
langgraph dev
```

Abre `http://localhost:2024` para interactuar con el agente a través de la interfaz de LangGraph Studio. La configuración se lee desde `langgraph.json`.

---

## Herramientas del agente

| Herramienta               | Descripción                                        | Cuándo se activa                                    |
| ------------------------- | -------------------------------------------------- | --------------------------------------------------- |
| `consultar_manual_viajes` | Búsqueda semántica (top-3 chunks) en el manual PDF | Preguntas sobre destinos, políticas, clima, hoteles |
| `generar_presupuesto`     | Cotización con opciones Estándar y Premium         | Cuando el usuario pide precios o presupuestos       |

---

## Ejemplo de conversación

```
[Cliente]: Quiero ir a Roma. ¿Es verdad que hay reglas de vestimenta?
           ¿Qué incluye el paquete?

[Agente]:  Sí, en Roma hay reglas de vestimenta para visitar lugares religiosos
           como el Vaticano. Se requiere cubrir hombros y rodillas...
           El paquete incluye vuelo, hotel y tours guiados.

[Cliente]: Entendido. Generame una cotización para Roma.

[Agente]:  PRESUPUESTO ROMA:
           1. Estándar (620 EUR): Vuelo + Hotel Domus + Tours a pie.
           2. Premium (1.400 EUR): Vuelo + Hotel Vista Coliseo + Vaticano VIP.
```

---

## Configuración de LangGraph

El archivo `langgraph.json` define el grafo del agente para uso con LangGraph CLI/Studio:

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./main.py:agent"
  },
  "env": ".env"
}
```
