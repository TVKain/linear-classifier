#!/bin/bash
#SBATCH --job-name=lc          # Job name
#SBATCH --output=logs/%j-lc.out  # Standard output log
#SBATCH --gres=gpu:1
#SBATCH --partition=physical-gpu                        # Partition/queue name
#SBATCH --cpus-per-task=32                      # CPU cores per task
#SBATCH --mem=32G                              # Memory per node

ENV_FILE=$1

if [ -z "$ENV_FILE" ]; then
    echo "Error: No environment file specified"
    exit 1
fi

if [ ! -f "$ENV_FILE" ]; then
    echo "Error: Environment file $ENV_FILE not found"
    exit 1
fi

# Load the specified environment file
source "$ENV_FILE"

# Create the artifact folder
mkdir -p "$ARTIFACT_FOLDER"

# Run the Python script
python ../lc_experiment.py \
    --model-path "$MODEL_PATH" \
    --source-lang "$BASE_LANG" \
    --target-lang "$TARGET_LANG" \
    --artifact-out "$ARTIFACT_FOLDER" 

echo "LC SINGLE JOB DONE"