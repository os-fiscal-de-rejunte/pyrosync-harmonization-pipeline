set -eu
python -m pip install -e . -r requirements-api.txt uv
export UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
export UV_PYTHON_DOWNLOADS=manual
python -m uv python install 3.11
python -m uv venv --python 3.11 .model-venv
python -m uv pip install --python .model-venv/bin/python -r modelo_preditivo/modelo/requirements.txt
