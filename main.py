#IMPORT
from pathlib import Path
import modules.costanti as costanti
from modules.offline import run_offline
from modules.online import run_online

if __name__ == "__main__":
    if not (costanti.ARCHIVE.exists() and Path(costanti.DOCSTORE_DIR).exists()):
        run_offline()
    run_online("Ho un'azienda con questi dati di bilancio: ricavi 1.000.000 €, ricavi dell'anno precedente 900.000 €, EBITDA 150.000 €, debiti finanziari a lungo termine 300.000 €, debiti finanziari a breve termine 100.000 €, liquidità 50.000 €, oneri finanziari 20.000 €. Simula uno scenario di rischio in cui i ricavi calano del 10%, i costi operativi aumentano del 5% e i tassi salgono di 2 punti percentuali. Mostrami in una tabella come cambia ogni indicatore rispetto alla situazione di partenza e spiegami quali sono i rischi principali.")
