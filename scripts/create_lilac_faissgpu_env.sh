#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_ENV_PREFIX="${BASE_ENV_PREFIX:-/venv/lilac-baseline}"
NEW_ENV_PREFIX="${NEW_ENV_PREFIX:-/venv/lilac-baseline-faissgpu}"

if [[ "$BASE_ENV_PREFIX" == "$NEW_ENV_PREFIX" ]]; then
    echo "NEW_ENV_PREFIX must differ from BASE_ENV_PREFIX." >&2
    exit 1
fi

if [[ -e "$NEW_ENV_PREFIX" ]]; then
    if [[ "${RESUME_EXISTING:-0}" != "1" ]]; then
        echo "Target environment already exists: $NEW_ENV_PREFIX" >&2
        echo "To continue setup in that environment, set RESUME_EXISTING=1." >&2
        exit 1
    fi
    if [[ ! -x "$NEW_ENV_PREFIX/bin/python" ]]; then
        echo "Existing target has no Python executable: $NEW_ENV_PREFIX" >&2
        exit 1
    fi
    echo "Continuing setup in existing environment $NEW_ENV_PREFIX"
else
    if [[ ! -x "$BASE_ENV_PREFIX/bin/python" ]]; then
        echo "Base environment Python not found: $BASE_ENV_PREFIX/bin/python" >&2
        echo "Set BASE_ENV_PREFIX to the lilac-baseline environment prefix." >&2
        exit 1
    fi
    if [[ -n "${CONDA_EXE:-}" && -x "$CONDA_EXE" ]]; then
        CONDA_BIN="$CONDA_EXE"
    elif command -v conda >/dev/null 2>&1; then
        CONDA_BIN="$(command -v conda)"
    else
        echo "Conda executable not found. Activate Conda or set CONDA_EXE." >&2
        exit 1
    fi

    echo "Cloning $BASE_ENV_PREFIX to $NEW_ENV_PREFIX"
    CONDA_PIP_INTEROP_ENABLED=false "$CONDA_BIN" create \
        --yes --prefix "$NEW_ENV_PREFIX" --clone "$BASE_ENV_PREFIX"
fi

NEW_PYTHON="$NEW_ENV_PREFIX/bin/python"
if "$NEW_PYTHON" -m pip show faiss-cpu >/dev/null 2>&1; then
    echo "Removing CPU-only FAISS from the new environment"
    "$NEW_PYTHON" -m pip uninstall --yes faiss-cpu
fi

echo "Installing FAISS GPU 1.16.1 (CUDA 12.6 runtime)"
"$NEW_PYTHON" -m pip install --upgrade faiss-gpu==1.16.1

echo "Testing FAISS GPU 0 with the project Indexer"
PYTHONPATH="$REPO_ROOT" "$NEW_PYTHON" - <<'PY'
import faiss
import torch

from src.lilac.retriever.indexer import Indexer

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA in the new environment.")
if not hasattr(faiss, "StandardGpuResources"):
    raise SystemExit("Installed FAISS does not expose StandardGpuResources.")

gpu_count = faiss.get_num_gpus()
if gpu_count < 1:
    raise SystemExit(f"FAISS reports no GPU devices (count={gpu_count}).")

indexer = Indexer()
indexer._embeddings = torch.tensor(
    [[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32
)
indexer._vector_dim = 2
indexer._idx2target = {
    "0": ["image-a.jpeg", "i_1"],
    "1": ["image-b.jpeg", "i_1"],
}
indexer.create_index(gpu_id=0)
result = indexer.knn_search(torch.tensor([0.9, 0.1]), top_k=1)
if result[0]["target"] != ["image-a.jpeg", "i_1"]:
    raise SystemExit(f"GPU FAISS returned an unexpected result: {result!r}")

print(
    f"FAISS {faiss.__version__}; PyTorch CUDA {torch.version.cuda}; "
    f"FAISS GPUs={gpu_count}; GPU index search passed."
)
PY

echo "Environment ready: $NEW_ENV_PREFIX"
echo "Activate it with: conda activate $NEW_ENV_PREFIX"
