#IMPORT
from pathlib import Path
import modules.costanti as c
from modules.offline import run_offline
from modules.online import run_online

if __name__ == "__main__":
    if not (c.ARCHIVE.exists() and Path(c.DOCSTORE_DIR).exists()):
        run_offline()
    run_online("Ciao")