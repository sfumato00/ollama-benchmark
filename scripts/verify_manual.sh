#!/bin/bash

echo ">>> Diagnostic Check for Ollama Benchmark"

# 1. Check if Ollama is running
if pgrep -x "ollama" > /dev/null
then
    echo "[PASS] Ollama process is running."
else
    echo "[FAIL] Ollama process NOT found. Try: nohup ollama serve > /var/log/ollama.log 2>&1 &"
fi

# 2. Check if Model is pulled
if ollama list | grep -q "llama3"
then
    echo "[PASS] llama3 model is available in Ollama."
else
    echo "[FAIL] llama3 model NOT found. Try: ollama pull llama3"
fi

# 3. Check Python Dependencies
if pip3 show requests > /dev/null 2>&1
then
    echo "[PASS] Python 'requests' library is installed."
else
    echo "[FAIL] Python 'requests' library NOT found. Try: pip3 install requests"
fi

echo ">>> Diagnostic Complete."
