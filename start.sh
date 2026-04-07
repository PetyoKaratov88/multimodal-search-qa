#!/bin/bash
set -e

echo "=== Starting Multimodal Search System ==="

# Start only Ollama first
echo "Starting Ollama..."
docker-compose up -d ollama

# Wait for Ollama to be ready
echo "Waiting for Ollama API..."
until curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; do
    sleep 2
done
echo "Ollama is ready!"

# Pull the model on the host side (shows progress)
echo "Pulling gemma4:e4b (9.6GB - this may take a while)..."
docker exec multimodal-ollama ollama pull gemma4:e4b

echo "Model ready! Starting app..."
docker-compose up --build app
