#!/usr/bin/env bash
#
# Convenience script for the Employee Attrition Risk Predictor.
#
# This script only manages the BACKEND. It trains the model if the
# artifact is missing, then starts the FastAPI server in the foreground.
# Run the frontend separately (see README.md) so the two processes are
# never blocked inside a single script.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"
MODEL_ARTIFACT="$SCRIPT_DIR/backend/artifacts/attrition_pipeline.joblib"

if [ ! -d "$VENV_DIR" ]; then
  echo "No virtual environment found at .venv -- creating one..."
  python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "Installing/verifying backend dependencies..."
pip install --quiet -r backend/requirements.txt

if [ ! -f "$MODEL_ARTIFACT" ]; then
  echo "Model artifact not found. Training the model now..."
  python backend/train_model.py
else
  echo "Model artifact found at $MODEL_ARTIFACT"
fi

echo ""
echo "Starting the FastAPI backend on http://127.0.0.1:8000 ..."
echo "In a separate terminal, start the frontend with:"
echo "  python -m http.server 5500 --directory frontend"
echo "Then open http://localhost:5500"
echo ""

uvicorn backend.app.main:app --reload
