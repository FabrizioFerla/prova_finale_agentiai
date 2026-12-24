#IMPORT
import json
import chromadb
import modules.costanti as costanti
from modules.storage import get_embed_model
from functools import cache
from pydantic import BaseModel, Field
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.llms import MockLLM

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
    collection = chromadb.PersistentClient(path=costanti.CHROMA_DIR).get_collection(costanti.COLLECTION)
    storage_context = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection),
        persist_dir= costanti.DOCSTORE_DIR,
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
        use_async=False,
        llm=MockLLM(),
    )

def cerca_documenti(query: str) -> dict:
    return {"risultati": [
        {"testo": r.node.get_content(), "score": float(r.score or 0), "metadata": r.node.metadata}
        for r in get_retriever().retrieve(query)
    ]}

@cache
def load_documents() -> list[dict]:
  """
  Carica i dati da un file json
  """
  with open(costanti.ARCHIVE, "r", encoding="utf-8") as f:
      archive_records = json.load(f)

  return archive_records


@cache
def extract_data(key: str) -> list[dict]:
    """Restituisce il contenuto associato alla chiave richiesta."""
    
    archive_records = load_documents()
    
    return archive_records[key]

@cache
def leggi_kpi() -> dict:
    """
    Restituisce i kpi
    """
    kpis = extract_data("kpi")
    
    return {"risultati": [
            {"fonti": k["fonti"], "kpi": k["kpi"], "valore": k["valore"], "calcolo": k["calcolo"]}
            for k in kpis
        ]}


def leggi_segnalazioni(anno: int | None = None, kpi: str | None = None) -> dict:
    """Restituisce le segnalazioni, filtrate per anno e/o KPI."""
    campi = ("id", "tipo", "descrizione", "anno", "kpi", "verificata", "fonti", "documenti")
    risultati = [
        {c: s[c] for c in campi}
        for s in extract_data("segnalazioni")
        if (anno is None or str(anno) in str(s["anno"]))
        and (kpi is None or kpi.lower() in str(s["kpi"] or "").lower())
    ]
    return {"totale": len(risultati), "risultati": risultati}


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
    """leggi_kpi non richiede parametri."""


class LeggiSegnalazioniInput(BaseModel):
    anno: int | None = Field(None, description="Anno, es. 2025. Impostalo sempre se la domanda indica un anno.")
    kpi: str | None = Field(None, description="Nome del KPI, solo se la domanda ne cita uno.")

class SimulaScenarioInput(BaseModel):
    pass

TOOL_SCHEMAS = [
    pydantic_to_tool_schema("cerca_documenti", "Cerca nei documenti finanziari i passaggi e le tabelle rilevanti, con fonte e pagina.", CercaDocumentiInput),
    pydantic_to_tool_schema("leggi_kpi","Restituisce i KPI finanziari estratti dai documenti, con anno, valore e fonti.",LeggiKpiInput),
    pydantic_to_tool_schema("leggi_segnalazioni","Restituisce le anomalie rilevate nei documenti: errori di quadratura nelle tabelle e valori incoerenti tra documenti diversi, con anno, KPI e fonti.", LeggiSegnalazioniInput),
    pydantic_to_tool_schema("simula_scenario", "Makes a reservation at the given restaurant", SimulaScenarioInput),
]

TOOL_FUNCTIONS = {
    "cerca_documenti": cerca_documenti,
    "leggi_kpi": leggi_kpi,
    "leggi_segnalazioni": leggi_segnalazioni,
    "simula_scenario": simula_scenario,
}