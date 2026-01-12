#!/bin/bash
set -e

if [ ! -x ".venv/bin/python" ]; then
  echo "Error: .venv not found. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo ">>> Running Unit Tests..."
.venv/bin/python -m unittest discover -s tests/unit -p "test_*.py"

# E2E tests are skipped by default. 
# To run them: export RUN_E2E=true && ./run_tests.sh
echo ">>> Running E2E Tests (will skip if RUN_E2E!=true)..."
.venv/bin/python -m unittest tests/e2e/test_e2e.py

echo ">>> All Tests Passed!"
