#!/bin/bash
export DB_PATH="data/gas_monitoring.db"

# Exit immediately if anything fails
set -e

echo "## Running src/main"

# Run the entry point
/opt/anaconda3/bin/python -m src.main


