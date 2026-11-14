from __future__ import annotations

import os
import threading
import time

import uvicorn

from backend.executar import STORAGE, update_model, update_status


def worker():
    update_status(
        ambiente="prévia gratuita",
        harmonizador="desativado: plano gratuito não oferece disco persistente",
        modelo="aguardando atualização",
    )
    while True:
        if not os.environ.get("FIRMS_MAP_KEY") or not os.environ.get("EARTHDATA_TOKEN"):
            update_status(modelo="credenciais NASA ausentes")
            time.sleep(3600)
            continue
        try:
            ok = update_model()
        except Exception as exc:
            update_status(modelo=f"falhou: {type(exc).__name__}")
            ok = False
        time.sleep(43200 if ok else 3600)


def main():
    os.environ["PYRO_DATA_ROOT"] = str(STORAGE)
    threading.Thread(target=worker, daemon=True, name="previsao").start()
    uvicorn.run("backend.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8765")))


if __name__ == "__main__":
    main()
