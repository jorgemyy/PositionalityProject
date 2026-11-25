#!/bin/bash
#SBATCH --account=blanca-clearlab2 --partition=blanca-clearlab2 --qos=blanca-clearlab2
#SBATCH --job-name=train_bio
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
export WANDB_PROJECT=wikibio-events
export WANDB_RUN_GROUP=$SLURM_JOB_ID

PROJECT_DIR=/projects/jemi2768/PositionalityProject/
VENV_DIR=$PROJECT_DIR/venvs/pos_venv

# activate env
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $VENV_DIR

cd $PROJECT_DIR

python train_bio_detector.py \
    --epochs 5 \
    --n_trials 5

echo "Task complete"
