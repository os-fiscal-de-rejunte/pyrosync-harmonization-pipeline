from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import quote, quote_plus

import uvicorn
from psycopg.conninfo import conninfo_to_dict

from backend.modelo_trava import TRAVA_MODELO

ROOT = Path(__file__).resolve().parent.parent
STORAGE = Path(os.environ.get("PYRO_DATA_ROOT", ROOT / "storage")).resolve()
LAKE = STORAGE / "lake"
MODEL = STORAGE / "modelo"
STATUS = STORAGE / "status.json"
REGIONS = tuple(
    x.strip()
    for x in os.environ.get(
        "PYRO_REGIOES", "cerrado_matopiba,pantanal_basin,california_sierra"
    ).split(",")
    if x.strip()
)


def update_status(**values):
    STORAGE.mkdir(parents=True, exist_ok=True)
    try:
        state = json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    state.update(values)
    state["atualizado_em_utc"] = datetime.now(UTC).isoformat()
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, STATUS)


def run_process(command, cwd, timeout):
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        output = result.stdout
        sensitive = [
            os.environ.get(key, "")
            for key in (
                "FIRMS_MAP_KEY",
                "EARTHDATA_TOKEN",
                "EARTHDATA_USERNAME",
                "EARTHDATA_PASSWORD",
                "DATABASE_URL",
                "BANCO",
            )
        ]
        dsn = os.environ.get("DATABASE_URL") or os.environ.get("BANCO")
        if dsn:
            with suppress(Exception):
                sensitive.append(conninfo_to_dict(dsn).get("password", ""))
        for value in sensitive:
            if value:
                output = output.replace(value, "[redacted]")
                output = output.replace(quote(value, safe=""), "[redacted]")
                output = output.replace(quote_plus(value, safe=""), "[redacted]")
        for line in output.splitlines()[-12:]:
            print(line[:2000], flush=True)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print("Processo excedeu o tempo limite.", flush=True)
        return False
    except OSError as exc:
        print(f"Processo indisponível: {type(exc).__name__}", flush=True)
        return False


def update_model():
    with TRAVA_MODELO:
        shutil.copytree(ROOT / "modelo_preditivo", MODEL, dirs_exist_ok=True)
        python = os.environ.get("PYRO_MODEL_PYTHON", str(ROOT / ".model-venv" / "bin" / "python"))
        update_status(modelo="atualizando")
        ok = run_process([python, "-m", "modelo.atualizar_grade"], MODEL, 3600)
        update_status(modelo="concluido" if ok else "falhou")
        return ok


def run_region(region, start, end, sources, static=False):
    command = [
        sys.executable,
        "-m",
        "pyrosync.cli.main",
        "run-all",
        "--start-date",
        start,
        "--end-date",
        end,
        "--region",
        region,
        "--include-static" if static else "--no-include-static",
    ]
    for source in sources:
        command += ["--source-api", source]
    return run_process(command, ROOT, 5400)


def worker():
    from backend.hidratacao import hydrate_lake

    dsn = os.environ.get("DATABASE_URL") or os.environ.get("BANCO")
    if not dsn:
        update_status(harmonizador="falhou: DATABASE_URL ausente")
        return
    os.environ["DATABASE_URL"] = dsn
    os.environ["PYROSYNC_DATA_DIR"] = str(LAKE)
    while True:
        try:
            update_status(harmonizador="hidratando banco")
            hydrate_lake(LAKE, dsn)
            break
        except Exception as exc:
            update_status(harmonizador=f"falhou na hidratacao: {type(exc).__name__}")
            time.sleep(300)
    model_due = 0.0
    masks_due = 0.0
    interval = max(3600, int(os.environ.get("PYRO_INTERVALO_SEGUNDOS", "21600")))
    while True:
        if time.monotonic() >= model_due:
            try:
                ok = update_model()
            except Exception as exc:
                update_status(modelo=f"falhou: {type(exc).__name__}")
                ok = False
            model_due = time.monotonic() + (43200 if ok else 3600)
        today = datetime.now(UTC).date()
        start = (today - timedelta(days=7)).isoformat()
        end = today.isoformat()
        results = {}
        for region in REGIONS:
            update_status(harmonizador=f"processando {region}")
            results[region] = (
                "concluido" if run_region(region, start, end, ("FIRMS", "POWER")) else "falhou"
            )
            update_status(regioes=results)
        update_status(
            harmonizador="concluido"
            if all(x == "concluido" for x in results.values())
            else "falhou"
        )
        if time.monotonic() >= masks_due:
            sources = ["ORNL_MODIS"]
            if os.environ.get("EARTHDATA_TOKEN"):
                sources.append("CMR_LPDAAC")
            extra_results = {}
            for region in REGIONS:
                update_status(fontes_adicionais=f"processando {region}")
                extra_results[region] = (
                    "concluido" if run_region(region, start, end, sources) else "falhou"
                )
            if os.environ.get("EARTHDATA_USERNAME") and os.environ.get("EARTHDATA_PASSWORD"):
                static = {}
                for region in REGIONS:
                    static[region] = (
                        "concluido"
                        if run_region(region, start, end, ("APPEEARS",), static=True)
                        else "falhou"
                    )
            else:
                static = "credenciais Earthdata necessárias para AppEEARS"
            update_status(fontes_adicionais=extra_results, appeears=static)
            masks_due = time.monotonic() + 86400
        time.sleep(interval)


def main():
    os.environ["PYRO_DATA_ROOT"] = str(STORAGE)
    threading.Thread(target=worker, daemon=True, name="harmonizador").start()
    uvicorn.run(
        "backend.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8765")), workers=1
    )


if __name__ == "__main__":
    main()
