#!/bin/bash
set -e

echo ">>> Starting Runpod Setup..."

# 1. System Updates & Basic Tools
echo ">>> Updating apt and installing base tools..."
apt-get update && apt-get install -y curl git python3 python3-pip

# 2. Install Ollama
echo ">>> Installing Ollama..."
curl -fsSL https://ollama.com/install.sh | sh

# 3. Start Ollama in the background
echo ">>> Starting Ollama service..."
nohup ollama serve > /var/log/ollama.log 2>&1 &
OLLAMA_PID=$!
sleep 5 # Give it a moment to start

# 4. Pull the specific model
MODEL_TAG="${OLLAMA_MODEL_TAG:-llama3:70b-instruct-q8_0}"
echo ">>> Pulling model: ${MODEL_TAG}"
ollama pull "${MODEL_TAG}"

# 5. Install Python Dependencies
echo ">>> Installing Python dependencies..."
pip3 install requests

echo ">>> Setup Complete!"
