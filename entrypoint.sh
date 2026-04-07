#!/bin/bash
set -e

echo "Waiting for Ollama to be ready..."
until curl -sf "${OLLAMA_BASE_URL}/api/tags" > /dev/null 2>&1; do
    sleep 2
done
echo "Ollama is ready!"

echo "Starting Streamlit..."
exec streamlit run app/main.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true
