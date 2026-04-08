#!/bin/bash

# Get the directory where the script is located
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Go up one level to the uoais root
UOAIS_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$UOAIS_ROOT"

# Path to the dataset (relative to the project root, one level up from uoais)
DATASET_PATH="../dataset/OCID-dataset/ARID20/table"

# Check if dataset path exists
if [ ! -d "$DATASET_PATH" ]; then
    echo "Error: Dataset path not found at $(readlink -f $DATASET_PATH)"
    exit 1
fi

# Iterate through all sequences in the table dataset (both top and bottom)
for seq in "$DATASET_PATH"/*/*; do
  # Each sequence directory must have an 'rgb' folder
  if [ -d "$seq/rgb" ]; then
    echo "--------------------------------------------------"
    echo "Processing sequence: $seq"
    echo "--------------------------------------------------"
    
    # Run the UOAIS-Net on the sequence
    # PYTHONPATH=. is used to ensure the 'utils' module can be imported
    PYTHONPATH=. .venv/bin/python tools/run_on_OCID.py \
        --dataset-path "$seq" \
        --use-cgnet
  fi
done

echo "Done processing all sequences in $DATASET_PATH."
