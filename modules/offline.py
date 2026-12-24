#IMPORT
import re
import json
import tiktoken
import modules.costanti as costanti
from modules.llm import get_llm
from pathlib import Path
from typing import Literal
from itertools import groupby
from pydantic import BaseModel
from collections import defaultdict
from llama_index.core.schema import TextNode
from modules.storage import VectorStoreIndex, build_index
from docling.document_converter import DocumentConverter
from llama_index.core.node_parser import SentenceSplitter
from docling_core.types.doc import DocItemLabel, TableItem, TextItem
from langchain_text_splitters import RecursiveCharacterTextSplitter

_enc = tiktoken.get_encoding(costanti.MODEL_ENCODING)

#CLASSI

class TableModel(BaseModel):
    id: str
    rows: list[dict]
    markdown: str
    source: str
    page: int | None = None
    section: str | None = None

class TextModel(BaseModel):
    text: str
    source: str
    label: DocItemLabel
    page: int | None = None
    section: str | None = None

class Metadata(BaseModel):
    source: str
    section: str | None = None
    type: Literal["text", "table"]
    page_start: int | None = None
    page_end: int | None = None
    table_id: str | None = None

class Abbinamento(BaseModel):
    etichetta: str
    kpi: costanti.KPI_STANDARD

class Abbinamenti(BaseModel):
    risultati: list[Abbinamento]

class FattoTesto(BaseModel):
    """Un valore numerico citato nel testo di un documento."""
    etichetta: str
    anno: int
    valore: float
    frase: str

class FattiTesto(BaseModel):
    fatti: list[FattoTesto]
    
class SegnalazioneLLM(BaseModel):
    tipo: Literal["dichiarazione_non_supportata", "incoerenza_interna",
                  "dato_mancante", "passaggio_ambiguo"]
    frase: str
    motivo: str

class SegnalazioniLLM(BaseModel):
    segnalazioni: list[SegnalazioneLLM]


class Segnalazione(BaseModel):
    """Una criticità, in formato filtrabile da agente e dashboard."""
    tipo: Literal["quadratura", "incoerenza_documenti", "calcolo_errato", "covenant",
                  "dichiarazione_non_supportata", "incoerenza_interna",
                  "dato_mancante", "passaggio_ambiguo"]
    origine: Literal["codice", "llm"]
    documenti: list[str]
    descrizione: str
    anno: int | None = None
    kpi: str | None = None
    pagina: int | None = None
    frase: str | None = None
    verificata: bool = True
    fonti: list[str] = []


# FASE OFFLINE

def list_pdfs(folder: Path) -> list[Path]:
    """Restituisce i file PDF presenti nella cartella."""
    return sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".pdf")

def parsing_pdf(file_path: Path, converter: DocumentConverter) -> tuple[list[TableModel], list[TextModel]]:
    """Estrae da un PDF le tabelle e i testi, con pagina e sezione di appartenenza."""
    document = converter.convert(file_path).document
    tables, texts = [], []
    section = None

    for item, _ in document.iterate_items():
        page = item.prov[0].page_no if item.prov else None

        if isinstance(item, TableItem):
            df = item.export_to_dataframe(doc=document)
            tables.append(TableModel(
                id=f"{file_path.stem}_page_{page}_table_{len(tables)}",
                rows=df.to_dict(orient="records"),
                markdown=df.to_markdown(index=False, disable_numparse=True),
                source=file_path.name,
                page=page,
                section=section,
            ))

        elif isinstance(item, TextItem):
            if item.label == DocItemLabel.SECTION_HEADER:
                section = item.text
            texts.append(TextModel(
                text=item.text,
                source=file_path.name,
                label=item.label,
                page=page,
                section=section,
            ))

    return tables, texts

def parse_corpus(folder: Path = costanti.DOCUMENTS) -> tuple[list[TableModel], list[TextModel]]:
    """Esegue il parsing di tutti i PDF della cartella."""
    converter = DocumentConverter()
    tables, texts = [], []
    for pdf in list_pdfs(folder):
        pdf_tables, pdf_texts = parsing_pdf(pdf, converter)
        tables.extend(pdf_tables)
        texts.extend(pdf_texts)
    return tables, texts

# Utility
def to_number(text: str) -> float | None:
    """
    Normalizza un numero in formato italiano.
    es. 36.555 -> 36555.0 ; (45.682) -> -45682.0 ; altrimenti None
    """
    text = str(text).replace("*", "").strip().rstrip("xX%").strip()
    negativo = text.startswith("(")
    text = text.strip("()").replace(".", "").replace(",", ".")
    try:
        numero = float(text)
    except ValueError:
        return None
    return -numero if negativo else numero

def _diversi(a: float, b: float, tolleranza: float) -> bool:
    """True se a e b differiscono più della tolleranza relativa (es. 0.02 = 2%)."""
    return abs(a - b) > tolleranza * max(abs(a), abs(b), 1e-9)


def _fonte(fatto: dict) -> str:
    """Da dove viene un fatto (file, pagina, tabella o frase), così l'agente può citarlo."""
    if fatto["table_id"]:
        return f"{fatto['source']}, pag. {fatto['page']}, tabella {fatto['table_id']}"
    pagina = f"pag. {fatto['page']}, " if fatto["page"] else ""
    return f"{fatto['source']}, {pagina}testo: \"{fatto['raw'][:120]}\""

def _verifica_frase(frase: str, testo: str) -> bool:
    """True se la frase citata dall'LLM è presente nel testo (spazi e maiuscole normalizzati)."""
    norm = lambda t: re.sub(r"\s+", " ", t).strip().lower()
    inizio = norm(frase)[:60]
    return bool(inizio) and inizio in norm(testo)

def _trova_pagina(frase: str, source: str, texts: list[TextModel],
                  tables: list[TableModel] = ()) -> int | None:
    """Pagina del documento in cui compare la frase, None se non si trova."""
    elementi = [(t.page, t.text) for t in texts if t.source == source]
    elementi += [(t.page, t.markdown) for t in tables if t.source == source]
    return next((pagina for pagina, testo in elementi if _verifica_frase(frase, testo)), None)

# Divisione dei documenti in blocchi per l'LLM
def count_tokens(text: str) -> int:
    """Stima dei token del testo (per eccesso)."""
    return int(len(_enc.encode(text)) * (1 + costanti.MARGINE_TOKENIZER))

def _budget(istruzioni: str) -> int:
    """Token disponibili per il documento, tolte le istruzioni del prompt."""
    budget = costanti.MAX_INPUT_TOKENS - count_tokens(istruzioni)
    if budget < 500:
        raise ValueError("Le istruzioni occupano quasi tutto il contesto: aumenta MAX_INPUT_TOKENS")
    return budget

def _split_lungo(testo: str, budget: int) -> list[str]:
    """Spezza un singolo elemento (paragrafo o tabella) troppo lungo."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=budget,
        chunk_overlap=0,
        length_function=count_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(testo)

def blocchi_documento(source: str, texts: list[TextModel], tables: list[TableModel],
                      budget: int) -> list[str]:
    """
    Divide un documento in blocchi di al massimo `budget` token.
    Paragrafi e tabelle restano interi e in ordine di pagina;
    un elemento viene spezzato solo se da solo supera il budget.
    """
    elementi = [(t.page or 0, t.text) for t in texts if t.source == source]
    elementi += [(t.page or 0, t.markdown) for t in tables if t.source == source]
    elementi.sort(key=lambda e: e[0])          # ordinamento stabile: i testi restano in ordine

    blocchi, corrente, token_correnti = [], [], 0
    for _, pezzo in elementi:
        parti = _split_lungo(pezzo, budget) if count_tokens(pezzo) > budget else [pezzo]
        for parte in parti:
            n = count_tokens(parte) + 2        # +2 per il separatore "\n\n"
            if corrente and token_correnti + n > budget:
                blocchi.append("\n\n".join(corrente))
                corrente, token_correnti = [], 0
            corrente.append(parte)
            token_correnti += n
    if corrente:
        blocchi.append("\n\n".join(corrente))
    return blocchi

# Traformazione testi e tabelle in Fatti
def raw_facts(tables: list[TableModel]) -> list[dict]:
    """Ogni cella numerica sotto una colonna con un anno diventa un fatto: fonte, etichetta, anno, valore."""
    facts = []
    for table in tables:
        for row in table.rows:
            celle = list(row.items())
            etichetta = re.sub(r"\(.*?\)", "", str(celle[0][1])).strip()
            for colonna, valore in celle[1:]:
                anno = re.search(r"(19|20)\d\d", str(colonna))
                numero = to_number(valore)
                if anno and numero is not None:
                    facts.append({
                        "source": table.source, "table_id": table.id, "page": table.page,
                        "label": etichetta, "year": int(anno.group()),
                        "value": numero, "raw": str(valore),
                    })
    return facts

def text_facts(texts: list[TextModel]) -> list[dict]:
    """
    Legge il testo di ogni documento con l'LLM, a blocchi che stanno nel contesto,
    e restituisce i valori numerici citati nello stesso formato di raw_facts.
    """
    istruzioni = (
        "Sei un analista finanziario. Dal testo seguente estrai SOLO i valori numerici "
        "esplicitamente scritti nel testo (importi, percentuali, multipli), con l'anno a cui si riferiscono. "
        "Gli importi vanno in migliaia di euro. Per ogni valore copia parola per parola la frase da cui lo prendi. "
        "Non calcolare nulla e non inventare valori.\n\n"
    )
    budget = _budget(istruzioni)

    facts, visti = [], set()
    for source in sorted({t.source for t in texts}):
        for blocco in blocchi_documento(source, texts, [], budget):     # solo testo, niente tabelle
            risposta = get_llm().invoke(istruzioni + blocco, FattiTesto)
            for f in risposta.fatti:
                if not _verifica_frase(f.frase, blocco):
                    continue
                chiave = (source, f.etichetta, f.anno, f.valore, f.frase)
                if chiave in visti:                                     # stesso fatto già estratto
                    continue
                visti.add(chiave)
                facts.append({
                    "source": source, "table_id": None,
                    "page": _trova_pagina(f.frase, source, texts),
                    "label": f.etichetta, "year": f.anno,
                    "value": f.valore, "raw": f.frase,
                })
    return facts

# Abbinamento etichette con KPI standard
def map_labels(etichette: list[str], blocco: int = 40) -> dict[str, str]:
    """
    Chiede all'LLM di abbinare ogni etichetta a un KPI di KPI_STANDARD.
    Le etichette vengono inviate a blocchi, così la risposta non supera il limite di token.
    """
    abbinamenti = {}
    for i in range(0, len(etichette), blocco):
        parte = etichette[i:i + blocco]
        prompt = ("Sei un esperto di finanza e contabilità. Per ogni etichetta presa da tabelle o testi di documenti "
                  "finanziari, indica il KPI standard corrispondente. Se non c'è corrispondenza, scrivi 'altro'. "
                  "Riporta ogni etichetta esattamente come è scritta.\n\n"
                  + "\n".join(f"- {etichetta}" for etichetta in parte))
        risposta = get_llm().invoke(prompt, Abbinamenti)
        abbinamenti.update({a.etichetta: a.kpi for a in risposta.risultati if a.kpi != "altro"})
    return abbinamenti

# Calcoli e controlli
def check_totals(tables: list[TableModel]) -> list[Segnalazione]:
    """
    Controlla le quadrature: nelle tabelle con righe "Totale" la somma delle voci
    deve coincidere con il totale. Gestisce anche subtotali seguiti da un totale generale.
    """
    segnalazioni = []
    for table in tables:
        if not table.rows or "totale" not in table.markdown.lower():
            continue
        prima, *colonne = table.rows[0].keys()                     # la prima colonna è l'etichetta
        righe = [(str(row[prima]).strip(), [to_number(row[c]) for c in colonne])
                 for row in table.rows]

        for i, colonna in enumerate(colonne):                      # una colonna (anno) alla volta
            anno = re.search(r"(19|20)\d\d", str(colonna))
            anno = int(anno.group()) if anno else None
            voci, subtotali = [], []

            for etichetta, numeri in righe:
                if all(n is None for n in numeri):                 # intestazione: si riparte
                    voci, subtotali = [], []
                    continue
                valore = numeri[i]
                if valore is None:
                    continue
                if not etichetta.lower().startswith("totale"):
                    voci.append(valore)
                    continue

                parziale, voci = sum(voci), []
                if subtotali and not _diversi(valore, sum(subtotali) + parziale, costanti.TOLLERANZA_QUADRATURA):
                    subtotali = []                                 # totale generale che torna
                    continue
                if _diversi(valore, parziale, costanti.TOLLERANZA_QUADRATURA):
                    segnalazioni.append(Segnalazione(
                        tipo="quadratura", origine="codice", documenti=[table.source],
                        anno=anno, pagina=table.page,
                        descrizione=f"'{etichetta}' (colonna {colonna}) indica {round(valore, 2)}, "
                                    f"ma la somma delle voci è {round(parziale, 2)} "
                                    f"(differenza {round(valore - parziale, 2)})",
                        fonti=[f"{table.source}, pag. {table.page}, tabella {table.id}"],
                    ))
                subtotali.append(valore)
    return segnalazioni

def compute_and_check(facts: list[dict], abbinamenti: dict[str, str],
                      tables: list[TableModel]) -> dict:
    """
    1. raccoglie i KPI letti nei documenti, con la fonte;
    2. calcola i KPI derivati (FORMULE), documento per documento;
    3. controlli: quadrature, stesso dato diverso tra documenti o nello stesso documento,
       valore dichiarato diverso da quello ricalcolato, covenant PFN/EBITDA.
    Restituisce {"kpi": [...], "segnalazioni": [...]}.
    """
    abbinamenti = {k.lower().strip(): v for k, v in abbinamenti.items()}

    # 1. KPI LETTI: (documento, anno, kpi) -> valore e fonte
    letti = {}
    occorrenze = defaultdict(list)                                    # tutti i valori, per il controllo interno
    for f in facts:
        kpi = abbinamenti.get(f["label"].lower().strip())
        if not kpi or f["value"] is None:
            continue
        occorrenze[(f["source"], f["year"], kpi)].append(f)
        # setdefault tiene la prima occorrenza: gli schemi principali vengono prima delle note
        letti.setdefault((f["source"], f["year"], kpi), {"valore": f["value"], "fonti": [_fonte(f)]})

    # 2. KPI CALCOLATI, per ogni documento e anno
    calcolati = {}

    def valore(doc, anno, kpi):
        """Preferisce il valore calcolato (es. pfn dalle sue componenti) a quello letto."""
        return calcolati.get((doc, anno, kpi)) or letti.get((doc, anno, kpi))

    coppie = sorted({(d, a) for d, a, _ in letti})                    # ogni coppia documento-anno

    for doc, anno in coppie:
        for kpi, (ingressi, funzione, formula, schema) in costanti.FORMULE.items():
            dati = [valore(doc, anno + scarto, nome) for nome, scarto in ingressi]
            if any(d is None for d in dati):                           # manca un dato: non si calcola
                continue
            numeri = [d["valore"] for d in dati]
            try:
                risultato = funzione(*numeri)
            except ZeroDivisionError:                                  # es. ebitda = 0
                continue
            calcolati[(doc, anno, kpi)] = {
                "valore": round(risultato, 4),
                # es. "pfn / ebitda = 33.200 / 9.100 = 3,65"
                "calcolo": f"{formula} = " + schema.format(*[round(n, 2) for n in numeri]) + f" = {round(risultato, 2)}",
                "fonti": list(dict.fromkeys(fonte for d in dati for fonte in d["fonti"])),
            }

    kpi = [{"documento": d, "anno": a, "kpi": k, "valore": v["valore"],
            "calcolo": "letto dal documento", "fonti": v["fonti"]}
           for (d, a, k), v in letti.items()]
    kpi += [{"documento": d, "anno": a, "kpi": k, **v} for (d, a, k), v in calcolati.items()]

    # 3. CONTROLLI
    segnalazioni = check_totals(tables)

    # 3a. stesso KPI, stesso anno, valori diversi in documenti diversi
    per_kpi = defaultdict(list)
    for (doc, anno, nome), v in letti.items():
        per_kpi[(anno, nome)].append((doc, v["valore"]))
    for (anno, nome), valori in per_kpi.items():
        primo = valori[0][1]
        if any(_diversi(primo, v, costanti.TOLLERANZA_DOCUMENTI) for _, v in valori[1:]):
            elenco = "; ".join(f"{doc}: {round(v, 2)}" for doc, v in valori)
            segnalazioni.append(Segnalazione(
                tipo="incoerenza_documenti", origine="codice", documenti=[doc for doc, _ in valori],
                anno=anno, kpi=nome, descrizione=f"{nome} ha valori diversi -> {elenco}",
                fonti=[fonte for doc, _ in valori for fonte in letti[(doc, anno, nome)]["fonti"]],
            ))

    # 3a-bis. stesso KPI, stesso anno, valori diversi nello stesso documento (es. tabella e testo)
    for (doc, anno, nome), fatti in occorrenze.items():
        distinti = []
        for f in fatti:
            if all(_diversi(f["value"], d["value"], costanti.TOLLERANZA_INTERNA) for d in distinti):
                distinti.append(f)
        if len(distinti) > 1:
            elenco = "; ".join(f"{round(d['value'], 2)} ('{d['label']}')" for d in distinti)
            segnalazioni.append(Segnalazione(
                tipo="incoerenza_interna", origine="codice", documenti=[doc], anno=anno, kpi=nome,
                pagina=distinti[1]["page"],
                descrizione=f"{nome} ha valori diversi nello stesso documento -> {elenco}",
                fonti=[_fonte(d) for d in distinti],
            ))

    # 3b. valore dichiarato diverso da quello ricalcolato
    for (doc_c, anno, nome), c in calcolati.items():
        for doc, v in per_kpi.get((anno, nome), []):
            if not _diversi(v, c["valore"], costanti.TOLLERANZA_CALCOLO):
                continue
            tipo = "calcolo_errato" if doc_c == doc else "incoerenza_documenti"
            segnalazioni.append(Segnalazione(
                tipo=tipo, origine="codice", documenti=list(dict.fromkeys([doc, doc_c])),
                anno=anno, kpi=nome,
                descrizione=f"{nome} dichiarato {round(v, 2)} in {doc}, "
                            f"ricalcolato dai dati di {doc_c}: {round(c['valore'], 2)} ({c['calcolo']})",
                fonti=list(dict.fromkeys(letti[(doc, anno, nome)]["fonti"] + c["fonti"])),
            ))

    # 3c. covenant: PFN/EBITDA (calcolato o letto) sopra la soglia contrattuale
    for doc, anno in coppie:
        c = valore(doc, anno, "pfn_ebitda")
        if c and c["valore"] > costanti.SOGLIA_COVENANT:
            segnalazioni.append(Segnalazione(
                tipo="covenant", origine="codice", documenti=[doc], anno=anno, kpi="pfn_ebitda",
                descrizione=f"PFN/EBITDA = {round(c['valore'], 2)}x supera la soglia "
                            f"di {costanti.SOGLIA_COVENANT}x" + (f" ({c['calcolo']})" if "calcolo" in c else ""),
                fonti=c["fonti"],
            ))

    return {"kpi": kpi, "segnalazioni": segnalazioni}

# Revisione documenti
def review_documents(texts: list[TextModel], tables: list[TableModel], risultati: dict) -> list[Segnalazione]:
    """
    L'LLM legge ogni documento a blocchi (testo + tabelle) insieme ai KPI calcolati
    per quel documento e restituisce le criticità qualitative.
    """
    segnalazioni = []
    for source in sorted({t.source for t in texts}):
        riepilogo_kpi = "\n".join(
            f" - {k['anno']} {k['kpi']}: {k['valore']}"
            for k in risultati["kpi"] if k["documento"] == source
        )
        istruzioni = (
            "Sei un revisore che fa un primo livello di lettura di documenti finanziari. "
            "Segnala SOLO criticità concrete: affermazioni non supportate o contraddette dai numeri, "
            "incoerenze tra sezioni, dati o allegati citati ma mancanti, passaggi ambigui. "
            "Stai leggendo UNA PARTE del documento: non segnalare come mancante un dato "
            "che potrebbe trovarsi in un'altra parte. "
            "Per ogni criticità copia parola per parola la frase del documento. "
            "Se non trovi nulla restituisci una lista vuota.\n\n"
            f"KPI calcolati dal sistema per questo documento:\n{riepilogo_kpi}\n\n"
            f"DOCUMENTO {source} (parte 99 di 99):\n" 
        )
        blocchi = blocchi_documento(source, texts, tables, _budget(istruzioni))

        for i, blocco in enumerate(blocchi, 1):
            prompt = istruzioni.replace("(parte 99 di 99)", f"(parte {i} di {len(blocchi)})") + blocco
            risposta = get_llm().invoke(prompt, SegnalazioniLLM)
            for s in risposta.segnalazioni:
                segnalazioni.append(Segnalazione(
                    tipo=s.tipo, origine="llm", documenti=[source], descrizione=s.motivo,
                    frase=s.frase, pagina=_trova_pagina(s.frase, source, texts, tables),
                    verificata=_verifica_frase(s.frase, blocco),
                ))
    return segnalazioni

# Gestione risultato e salvataggio su archivio
def extract_kpis(tables: list[TableModel], texts: list[TextModel]) -> dict:
    """
    raw_facts + text_facts -> map_labels -> compute_and_check -> review_documents.
    Restituisce {"kpi", "segnalazioni", "abbinamenti"}.
    """
    facts = raw_facts(tables) + text_facts(texts)
    etichette = sorted({f["label"] for f in facts})
    abbinamenti = map_labels(etichette)
    risultato = compute_and_check(facts, abbinamenti, tables)
    risultato["segnalazioni"] += review_documents(texts, tables, risultato)
    # id progressivo: permette ad agente e dashboard di riferirsi alla singola segnalazione
    risultato["segnalazioni"] = [{"id": f"S{i:03d}", **s.model_dump()}
                                 for i, s in enumerate(risultato["segnalazioni"], 1)]
    risultato["abbinamenti"] = abbinamenti
    return risultato

def save_archive(risultato: dict, path: Path = costanti.ARCHIVE) -> None:
    """Salva KPI, segnalazioni e abbinamenti in un file JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(risultato, f, ensure_ascii=False, indent=2)

# 3. INDICIZZAZIONE
def text_to_nodes(texts: list[TextModel], chunk_size: int = 256, chunk_overlap: int = 30) -> list[TextNode]:
    """Raggruppa i testi per (sezione, documento) e li divide in chunk con il SentenceSplitter."""
    nodes = []
    for (section, source), group in groupby(texts, key=lambda x: (x.section, x.source)):
        items = [g for g in group if g.label != DocItemLabel.SECTION_HEADER]
        if not items:
            continue
        pages = [item.page for item in items if item.page is not None]

        metadata = Metadata(
            source=source,
            section=section,
            type="text",
            page_start=min(pages) if pages else None,
            page_end=max(pages) if pages else None,
        )
        nodes.append(TextNode(
            text="\n\n".join(item.text for item in items),
            metadata=metadata.model_dump(exclude_none=True),
            excluded_embed_metadata_keys=["type", "page_start", "page_end"],
        ))

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.get_nodes_from_documents(nodes)

def table_to_nodes(tables: list[TableModel]) -> list[TextNode]:
    """Un TextNode per tabella (markdown + metadata): le tabelle non vengono divise in chunk."""
    nodes = []
    for table in tables:
        metadata = Metadata(
            source=table.source,
            section=table.section,
            type="table",
            page_start=table.page,
            page_end=table.page,
            table_id=table.id,
        )
        nodes.append(TextNode(
            text=table.markdown,
            metadata=metadata.model_dump(exclude_none=True),
            excluded_embed_metadata_keys=["type", "page_start", "page_end"],
        ))
    return nodes



# PIPELINE OFFLINE
def run_offline() -> VectorStoreIndex:
    tables, texts = parse_corpus(costanti.DOCUMENTS)

    risultato = extract_kpis(tables, texts)
    save_archive(risultato)

    nodes = text_to_nodes(texts) + table_to_nodes(tables)
    return build_index(nodes)