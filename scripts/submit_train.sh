#!/bin/bash
#SBATCH --job-name=ssm-tracking
#SBATCH --partition=ouheptmp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --container=el9hw
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=jacksonburzynski@gmail.com

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
source /home/jburzyns/.local/share/mamba/etc/profile.d/mamba.sh
mamba activate ssm_tracking

export PYTHONUNBUFFERED=1

# The env's mamba-ssm was compiled from source against the installed torch
# (see README) — fail loudly rather than triggering an hours-long rebuild.
python -c "import mamba_ssm" 2>/dev/null || {
    echo "ERROR: mamba-ssm not importable in env 'ssm_tracking'." >&2
    exit 1
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REPO=/home/jburzyns/ssm_tracking

# Dataset: configs/trackml_pixel.yaml or configs/colliderml_pixel.yaml
CONFIG="$REPO/configs/trackml_pixel.yaml"
TAG=$(basename "$CONFIG" .yaml)

# Full training: no data.max_events override (all discovered events).
# TrackML pixel events hold up to ~1400 targets at min_pt=1 GeV, so give the
# matcher enough query slots.
N_TRACK_QUERIES=2048
MAX_EPOCHS=50
WARMUP_STEPS=1000
LR=1e-4
NUM_WORKERS=8          # matches --cpus-per-task

EXPERIMENT_NAME="${TAG}-$(date +%Y%m%d-%H%M%S)"

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
cd "$REPO"
mkdir -p logs

ssm-tracking-train \
    --config "$CONFIG" \
    --set \
        model.n_track_queries="$N_TRACK_QUERIES" \
        training.max_epochs="$MAX_EPOCHS" \
        training.warmup_steps="$WARMUP_STEPS" \
        training.lr="$LR" \
        training.num_workers="$NUM_WORKERS" \
        experiment_name="$EXPERIMENT_NAME"
