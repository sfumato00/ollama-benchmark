#!/bin/bash
set -e

echo ">>> Running Unit Tests..."
.venv/bin/python -m unittest discover -s tests/unit -p "test_*.py"

# E2E tests are skipped by default. 
# To run them: export RUN_E2E=true && ./run_tests.sh
echo ">>> Running E2E Tests (will skip if RUN_E2E!=true)..."
.venv/bin/python -m unittest tests/e2e/test_e2e.py

echo ">>> All Tests Passed!"
