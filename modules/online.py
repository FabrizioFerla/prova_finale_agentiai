#IMPORT
import json
import modules.tools as tools
from modules.llm import get_llm
from pydantic import BaseModel, Field


#CLASSI
class Problem(BaseModel):
    type_: str = Field(description="Problem type: completeness | accuracy | coherence | usefulness")
    description: str = Field(description="Description of the problem found")


class Critique(BaseModel):
    quality_score: int = Field(description="Quality score from 0 to 10")
    is_satisfactory: bool = Field(description="True if the answer is acceptable (score >= 7)")
    problems: list[Problem] = Field(default_factory=list, description="List of problems found")
    suggestions: list[str] = Field(default_factory=list, description="Suggestions for improvement")
    judgment: str = Field(description="Brief motivation for the score")

class ReflexionEntry(BaseModel):
    """A single iteration in the Reflexion journal."""
    iteration: int
    answer: str
    trace: list[dict]
    critique: Critique

class ReflexionResult(BaseModel):
    """Complete result of a Reflexion execution."""
    final_answer: str
    iterations: int
    final_score: int
    history: list[ReflexionEntry]

#FASE ONLINE

# PROMPT
REACT_SYSTEM_PROMPT = """
Sei un assistente per l'analisi di documenti finanziari. Segui lo schema ReAct: Ragiona → Agisci → Osserva.

- Per ogni domanda sui documenti usa i tool: non inventare mai numeri.
- Cita sempre la fonte (file e pagina).
- Se l'informazione non si trova, dillo chiaramente.
- Se la domanda non richiede i documenti (es. un saluto), rispondi direttamente.
- Rispondi nella lingua dell'utente.
- PFN significa "Posizione Finanziaria Netta".
- Per spiegare i calcoli usa solo "calcolo" e "passaggi" restituiti dal tool. Non introdurre valori o ipotesi assenti dai dati.
- PFN/EBITDA e copertura oneri sono multipli: esprimi valori e variazioni con "x", non in punti percentuali.
- Scrivi le formule in testo semplice, senza LaTeX.
"""

REFLECTOR_PROMPT = f"""Sei un critico esperto che valuta le risposte degli agenti AI.
Il tuo compito è identificare DEBOLEZZE, ERRORI e LACUNE nella risposta,
non lodare ciò che è corretto.

Valuta la risposta secondo questi criteri:
1. COMPLETEZZA: mancano informazioni importanti?
2. ACCURATEZZA: ci sono affermazioni potenzialmente errate o non verificate?
3. COERENZA: la risposta è logicamente consistente?
4. UTILITÀ: risponde davvero alla domanda posta?

Rispondi SEMPRE in JSON rispettando questo schema:
{json.dumps(Critique.model_json_schema(), indent=4)}

Se quality_score >= 7 e non ci sono problemi gravi, imposta is_satisfactory: true.
Se la risposta non fornisce le informazioni richieste a causa di un errore di un tool,
quality_score deve essere <= 3 e is_satisfactory false. Suggerisci un tool alternativo
tra: cerca_documenti, leggi_kpi, leggi_segnalazioni.
Se invece i tool hanno funzionato e il dato non esiste nei documenti, dirlo
chiaramente è una risposta corretta.
- Ricontrolla ogni calcolo scritto nella risposta, non solo il risultato finale.
- Se la risposta contiene un dato inventato, un calcolo errato o un termine finanziario sbagliato, "soddisfacente" deve essere False, qualunque sia il punteggio.
"""

# ReAct Agent
def react_agent(
    question: str,
    system_prompt: str = REACT_SYSTEM_PROMPT,
    max_steps: int = 10,
) -> tuple[str, list[dict]]:
    """Agente ReAct: loop Reason → Act → Observe fino a Final Answer.

    Restituisce (risposta_finale, trace) dove trace è la lista di azioni eseguite.

    Args:
        question: La richiesta dell'utente in linguaggio naturale.
        system_prompt: Il system prompt da usare.
        superficial: Se True, usa un prompt superficiale che scoraggia l'uso dei tool.
        max_steps: Numero massimo di iterazioni.

    Returns:
        tuple[str, list[dict]]: (risposta_finale, trace)
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    trace = []

    for step in range(1, max_steps + 1):
        print(f">> 🔄 Step {step}")

        message = get_llm().invoke(messages, use_tools=True)
        messages.append(message)

        # Nessun tool call → risposta finale
        if not message.tool_calls:
            risposta = message.content or ""
            print(f"\t🎯 LLM: {risposta[:300]}")
            return risposta, trace

        if message.content:
            print(f"\t🧠 Reason: {message.content}")

        for tool_call in message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]        # già un dict, niente json.loads
            print(f"\t🔧 Action: {tool_name}({tool_args})")

            if tool_name in tools.TOOL_FUNCTIONS:
                try:
                    result = tools.TOOL_FUNCTIONS[tool_name](**tool_args)
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}
            else:
                result = {"error": f"Tool '{tool_name}' not found"}

            observation = json.dumps(result, ensure_ascii=False)
            print(f"\t📦 Observation: {observation[:300]}")
            trace.append({"step": step, "tool": tool_name, "args": tool_args, "observation": observation})
            messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": observation})

    return "⚠️ Numero massimo di step raggiunto.", trace

# REFLECTOR
def reflector(
    question: str,
    answer: str,
    trace: list[dict]
) -> Critique:
    """The Reflector: critiques the agent's response.

    Args:
        question: the user's original question.
        answer: the response produced by the agent to evaluate.
        trace: the actions performed by the agent (list of dicts with step/tool/observation).

    Returns:
        Critique: Pydantic object with score, problems, suggestions and judgment.
    """
    trace_str = json.dumps(trace, ensure_ascii=False, indent=2) if trace else "No actions recorded"

    
    messages=[
        {"role": "system", "content": REFLECTOR_PROMPT},
        {"role": "user", "content": f"""

            ORIGINAL QUESTION: {question}

            ACTIONS PERFORMED BY THE AGENT:
            {trace_str}

            RESPONSE TO EVALUATE:
            {answer}

            Provide your critique in JSON."""}
        ]
    
    return get_llm().invoke(messages, Critique)


# Refletion Agent
def reflexion_agent(question: str, max_iterations) -> ReflexionResult:
    """Complete Reflexion agent: ReAct + Reflector + Critical Memory.

    Loop:
    1. Execute the task with ReAct → get answer
    2. The Reflector critiques the answer
    3. If not satisfactory: enrich the task with critiques and retry
    4. Repeat until satisfactory or max iterations

    Args:
        question: the original question from the user.
        max_iterations: maximum number of Reflexion cycles.

    Returns:
        ReflexionResult with final answer, score, complete history.
    """

    history: list[ReflexionEntry] = []
    critical_memory: list[Critique] = []  # accumulate critiques

    # Loop di Reflexion
    for iteration in range(1, max_iterations + 1):
        print(f"\n🔄 ITERATION {iteration}/{max_iterations}")
        print("-" * 50)

        # ----------------- Step 1: Arricchisci la domanda con i feedback critici (se presenti) -----------------
        #
        #   - iterazione 0: avrò la stessa domanda originale
        #   - iterazioni successive: se ho feedback critici, li aggiungo alla domanda per guidare il ReAct agent a migliorare
        enriched_question = question
        if critical_memory:
            problems_str = "\n".join(
                f"- [{p.type_.upper()}] {p.description}"
                for critique in critical_memory
                for p in critique.problems
            )
            suggestions_str = "\n".join(
                f"- {s}"
                for critique in critical_memory
                for s in critique.suggestions
            )
            enriched_question = f"""{question}

                IMPORTANT NOTE: This is attempt #{iteration}.
                Problems identified in previous responses:
                {problems_str}

                Suggestions for improvement:
                {suggestions_str}

                Make sure to address ALL these problems in your response."""

        # ------------------ Step 2: Esegui il ReAct Agent con la domanda (arricchita) -----------------
        print("************* 1. ReAct Agent Execution *************")

        print(f"⚙️  Esecuzione ReAct Agent")
        answer, trace = react_agent(enriched_question, max_steps=10)
        print(f"📝 Risposta ReAct Agent (parziale): {answer[:200]}..")

        print("****************************************************")

        print("************* 2. Reflexion Agent Execution *************")
        # ------------------ Step 3: Reflexion - critica la risposta e aggiorna la memoria critica -----------------
        print(f"\n🪞 Reflexion Agent Execution")
        critique = reflector(question, answer, trace)
        # aggiungo la critica alla memoria critica (anche se non soddisfacente, per tenere traccia di tutti i feedback)
        # se non soddisfacente, questa critica guiderà l'arricchimento della domanda alla prossima iterazione
        critical_memory.append(critique)

        print(f"📊 Punteggio: {critique.quality_score}/10")
        print(f"{'✅' if critique.is_satisfactory else '❌'} Soddisfacente: {critique.is_satisfactory}")
        if critique.problems:
            print(f"⚠️  Problemi: {[p.description for p in critique.problems]}")
        if critique.suggestions:
            print(f"💡 Suggerimenti: {critique.suggestions}")

        # Salvo tutto nella storia delle iterazioni
        history.append(
            ReflexionEntry(
                iteration=iteration,
                answer=answer,
                trace=trace,
                critique=critique,
            )
        )

        # ------------------ Step 4: Se la risposta è soddisfacente, interrompi il ciclo -----------------
        if critique.is_satisfactory:
            print(f"\n✅ RISPOSTA ACCETTATA all'iterazione {iteration}!")
            break

        if iteration < max_iterations:
            print(f"\n🔁 Non soddisfacente. Riprovo con i feedback...")

        print("****************************************************")

    # Estrai la risposta finale e il punteggio finale dalla storia
    final_answer = history[-1].answer
    final_score = history[-1].critique.quality_score

    print(f"\n{'='*65}")
    print(f"📊 RIEPILOGO REFLEXION:")
    print(f"   Numero di iterazioni: {len(history)}")
    print(f"   Punteggio finale: {final_score}/10")
    print(f"\n✅ RISPOSTA FINALE:")
    print(final_answer)

    return ReflexionResult(
        final_answer=final_answer,
        iterations=len(history),
        final_score=final_score,
        history=history,
    )
    
# PIPELINE ONLINE
def run_online(question: str, max_iterators= 3) -> str:
    result = reflexion_agent(question, max_iterations=max_iterators)
    
    return result