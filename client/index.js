// ===== Configurazione server =====
const API_URL = "http://127.0.0.1:8001/chat";
const TIMEOUT_MS = 30000;

// Id utente persistente nel browser (da sostituire se hai un login)
function ottieniUserId() {
  let id = localStorage.getItem("user_id");
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem("user_id", id);
  }
  return id;
}

const userId = ottieniUserId();
let sessionId = null; // assegnato dal server alla prima risposta

// Corrisponde a ChatRequest
function creaRichiesta(testo) {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      session_id: sessionId,
      message: testo,
    }),
  };
}

// Corrisponde a ChatResponse
function leggiRisposta(dati) {
  sessionId = dati.session_id;
  return dati.reply;
}

// ===== Elementi della pagina =====
const finestra = document.querySelector(".chat-window");
const lista = document.querySelector(".message-list");
const input = document.querySelector(".message-input");
const bottone = document.querySelector(".send-button");

// ===== Chiamata al server =====
async function chiamaServer(testo) {
  const res = await fetch(API_URL, {
    ...creaRichiesta(testo),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });

  if (!res.ok) throw new Error(`Il server ha risposto ${res.status}`);

  const risposta = leggiRisposta(await res.json());
  if (typeof risposta !== "string") {
    throw new Error("Formato della risposta non previsto");
  }
  return risposta;
}

// ===== Interfaccia =====
function aggiungiMessaggio(testo, tipo) {
  const li = document.createElement("li");
  li.className = `message ${tipo}`;
  li.textContent = testo; // textContent e non innerHTML: evita XSS
  lista.appendChild(li);
  finestra.scrollTop = finestra.scrollHeight;
  return li;
}

let inAttesa = false;

async function invia() {
  const testo = input.value.trim();
  if (!testo || inAttesa) return;

  inAttesa = true;
  bottone.disabled = true;
  input.value = "";
  aggiungiMessaggio(testo, "user");
  const attesa = aggiungiMessaggio("...", "server");

  try {
    attesa.textContent = await chiamaServer(testo);
  } catch (err) {
    console.error(err);
    attesa.className = "message error";
    attesa.textContent =
      err.name === "TimeoutError"
        ? "Il server non ha risposto in tempo."
        : `Errore: ${err.message}`;
  } finally {
    inAttesa = false;
    bottone.disabled = false;
    input.focus();
    finestra.scrollTop = finestra.scrollHeight;
  }
}

bottone.addEventListener("click", invia);
input.addEventListener("keydown", (e) => {
  // isComposing: non inviare mentre si compone un carattere (IME)
  if (e.key === "Enter" && !e.isComposing) invia();
});