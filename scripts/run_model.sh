#!/bin/bash
#SBATCH --partition=aa100 --qos=gpu-normal
#SBATCH --job-name=run_model
#SBATCH --output=outputs/%x-%j.out
#SBATCH --error=outputs/%x-%j.err
#SBATCH --time=06:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --mail-type="ALL"
#SBATCH --mail-user="jemi2768@colorado.edu"
#SBATCH --gres=gpu:a100-40gb:3

#set -e

# Restore user environment
#export USER=jemi2768
#export LOGNAME=jemi2768
#export HOME=/home/jemi2768

#source /curc/sw/lmod/8.2.7/init/bash

# Initialize existing Anaconda installation directly
# export CONDA_EXE=/curc/sw/anaconda3/2023.09/bin/conda
# source /curc/sw/anaconda3/2023.09/etc/profile.d/conda.sh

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
# source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $VENV_DIR

# activate server, send server log to outputs folder
ollama serve > $PROJECT_DIR/outputs/serve_${SLURM_JOB_ID}.log 2>&1 &

sleep 10 

cd $PROJECT_DIR

python main.py \
    --retrieval_mode 'Std RAG' 'Evnt RAG' \
    --summary_mode General Career Personal \
    --retrieval_display_mode Hard Soft \
    --mask_headers True False \
    --num_calls 200 \
    --eval_k 10 \
    --prompt_k 10 \
    --n 1 \
    --model llama3.1:8b

echo "Task complete"
