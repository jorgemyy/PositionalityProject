#!/bin/bash
#SBATCH --account=blanca-clearlab2 --partition=blanca-clearlab2 --qos=blanca-clearlab2
#SBATCH --job-name=run_model
#SBATCH --output=outputs/%x-%j.out
#SBATCH --error=outputs/%x-%j.err
#SBATCH --time=5:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --mail-type="ALL"
#SBATCH --mail-user="jemi2768@colorado.edu"
#SBATCH --gres=gpu:1

# load conda
module purge
module load anaconda

# load gpu info
module load cuda

# set host, override models directory
export OLLAMA_HOST=127.0.0.1:3167
export OLLAMA_MODELS=/scratch/alpine/jemi2768/ollama/models
export OLLAMA_FLASH_ATTENTION=1

PROJECT_DIR=/projects/jemi2768/PositionalityProject/
VENV_DIR=$PROJECT_DIR/venvs/pos_venv

# activate env
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $VENV_DIR

# activate server, send server log to outputs folder
ollama serve > $PROJECT_DIR/outputs/serve_${SLURM_JOB_ID}.log 2>&1 &

sleep 10 

cd $PROJECT_DIR

python main.py \
    --retrieval_mode 'Std RAG' \
    --summary_mode General Career Personal \
    --retrieval_display_mode Hard Soft \
    --mask_headers True False \
    --num_calls 1 \
    --eval_k 10 \
    --prompt_k 10 \
    --n 1 \
    --model tinyllama:latest \
    --debug

echo "Task complete"
