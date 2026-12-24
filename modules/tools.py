#IMPORT
import chromadb
import modules.costanti as c
from modules.storage import get_embed_model
from functools import cache
from pydantic import BaseModel, Field
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext, VectorStoreIndex

def pydantic_to_tool_schema(name: str, description: str, params_model: BaseModel | None) -> dict:
    """Genera un tool schema da un modello Pydantic."""
    schema = params_model.model_json_schema() if params_model else {"type": "object", "properties": {}}
    if params_model:
        schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": schema
        }
    }

@cache
def get_index() -> VectorStoreIndex:
    """Ricarica da disco l'indice creato nella fase offline."""
    collection = chromadb.PersistentClient(path=c.CHROMA_DIR).get_collection(c.COLLECTION)
    storage_context = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection),
        persist_dir= c.DOCSTORE_DIR,
    )
    return VectorStoreIndex(nodes=[], storage_context=storage_context,
                            embed_model=get_embed_model())

@cache
def get_retriever() -> QueryFusionRetriever:
    index = get_index()
    return QueryFusionRetriever(
        retrievers=[
            BM25Retriever.from_defaults(docstore=index.docstore, similarity_top_k=5),
            index.as_retriever(similarity_top_k=5),
        ],
        retriever_weights=[0.4, 0.6],
        mode="relative_score",
        similarity_top_k=5,
        num_queries=1,
        use_async=False
    )

def cerca_documenti(query: str) -> dict:
    return {"risultati": [
        {"testo": r.node.get_content(), "score": float(r.score or 0), "metadata": r.node.metadata}
        for r in get_retriever().retrieve(query)
    ]}

def leggi_kpi() -> dict:
    pass


def leggi_segnalazioni() -> dict:
    pass


def simula_scenario() -> dict:
    pass

class CercaDocumentiInput(BaseModel):
    query: str = Field(
            ...,
            min_length=1,
            description=(
                "Domanda o parole chiave da cercare nei documenti. "
                "Deve essere specifica e autosufficiente: includi entità, "
                "metrica e periodo, se noti. Es: 'ricavi netti 2023 Gruppo X'."
            ),
        )

class LeggiKpiInput(BaseModel):
    pass

class LeggiSegnalazioniInput(BaseModel):
    pass

class SimulaScenarioInput(BaseModel):
    pass

TOOL_SCHEMAS = [
    pydantic_to_tool_schema("cerca_documenti", "Cerca nei documenti finanziari i passaggi e le tabelle rilevanti, con fonte e pagina.", CercaDocumentiInput),
    pydantic_to_tool_schema("leggi_kpi", "Finds nearby restaurants, filterable by cuisine and radius", LeggiKpiInput),
    pydantic_to_tool_schema("leggi_segnalazioni", "Returns full details and reviews for a restaurant", LeggiSegnalazioniInput),
    pydantic_to_tool_schema("simula_scenario", "Makes a reservation at the given restaurant", SimulaScenarioInput),
]

TOOL_FUNCTIONS = {
    "cerca_documenti": cerca_documenti,
    "leggi_kpi": leggi_kpi,
    "leggi_segnalazioni": leggi_segnalazioni,
    "simula_scenario": simula_scenario,
}

TOOL_SCHEMAS = [
    pydantic_to_tool_schema("cerca_documenti", "Cerca nei documenti finanziari i passaggi e le tabelle rilevanti, con fonte e pagina.", CercaDocumentiInput),
    pydantic_to_tool_schema("leggi_kpi", "Finds nearby restaurants, filterable by cuisine and radius", LeggiKpiInput),
    pydantic_to_tool_schema("leggi_segnalazioni", "Returns full details and reviews for a restaurant", LeggiSegnalazioniInput),
    pydantic_to_tool_schema("simula_scenario", "Makes a reservation at the given restaurant", SimulaScenarioInput),
]

TOOL_FUNCTIONS = {
    "cerca_documenti": cerca_documenti,
    "leggi_kpi": leggi_kpi,
    "leggi_segnalazioni": leggi_segnalazioni,
    "simula_scenario": simula_scenario,
}