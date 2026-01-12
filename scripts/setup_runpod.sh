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
MODEL_TAG="llama3:8b-instruct-q8_0"
# Note: Ollama might use slightly different tags. 
# "llama3" is the family. standard "llama3" is usually 4bit. 
# We need to ensure we get Q8. 
# If exact Q8 tag isn't in default library, we might need a Modelfile.
# For now, let's assume standard llama3:8b (which is usually Q4) for testing the script structure,
# or we can try to find a specific Q8 tag. 
# A common convention is 'llama3:8b-text-q8_0' or similar if pushed by users.
# Let's stick to 'llama3' for the script's initial version, and we will refine the specific Q8 pull command later.
echo ">>> Pulling Llama 3 (Defaulting to library version for now)..."
ollama pull llama3

# 5. Install Python Dependencies
echo ">>> Installing Python dependencies..."
pip3 install requests

echo ">>> Setup Complete!"
