#IMPORT
from pathlib import Path
import modules.costanti as costanti
from modules.offline import run_offline
from modules.online import run_online
from modules.tools import leggi_segnalazioni

if __name__ == "__main__":
    if not (costanti.ARCHIVE.exists() and Path(costanti.DOCSTORE_DIR).exists()):
        run_offline()
    run_online("Dammi tutte le segnalazioni de 2025 ")
