#!/bin/bash
# ============================================================================
# SLURM batch script — Training Q-uper Mario sul cluster DMI
#
# Uso:
#   sbatch cluster/train.sh                               # default: 10000 episodi, 8 env paralleli
#   sbatch cluster/train.sh --episodes 20000              # più episodi
#   sbatch cluster/train.sh --episodes 5000 --n-envs 4    # meno parallelismo
#   RESUME=checkpoints/.../mario_latest.chkpt sbatch cluster/train.sh  # resume
#   MODE=single sbatch cluster/train.sh                   # train.py (single env)
#
# Per il primo avvio eseguire prima:  bash cluster/setup.sh
# ============================================================================

# ┌────────────────────────────────────────────────────────┐
# │  CONFIGURA QUI — modifica account/partition/qos/email  │
# └────────────────────────────────────────────────────────┘
#SBATCH --job-name=mario-train
#SBATCH --account=dl-course-q2
#SBATCH --partition=dl-course-q2
#SBATCH --qos=gpu-xlarge
#SBATCH --mem=48G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1,shard:21504
#SBATCH --time=12:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=bellamacina50@gmail.com
#SBATCH --output=logs/slurm-train-%j.log
#SBATCH --error=logs/slurm-train-%j.log

# ── Variabili progetto ────────────────────────────────────────────────────────
MODE="${MODE:-fast}"           # "fast" = train_fast.py (parallel), "single" = train.py
EPISODES="${EPISODES:-10000}"  # Numero di episodi
N_ENVS="${N_ENVS:-8}"          # Numero di ambienti paralleli (solo fast mode)
RESUME="${RESUME:-}"           # Path checkpoint per resume (vuoto = da zero)
LOG_EVERY="${LOG_EVERY:-50}"   # Log ogni N episodi

# ── Setup ambiente ───────────────────────────────────────────────────────────
set -e

echo "╔══════════════════════════════════════════════╗"
echo "║    Q-UPER MARIO — CLUSTER TRAINING (DMI)      ║"
echo "╠══════════════════════════════════════════════╣"
echo "║  Job ID:    ${SLURM_JOB_ID}"
echo "║  Node:      $(hostname)"
echo "║  Date:      $(date)"
echo "║  Mode:      ${MODE}"
echo "║  Episodes:  ${EPISODES}"
echo "║  N-envs:    ${N_ENVS}"
echo "║  Resume:    ${RESUME:-none}"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Crea directory logs se non esiste
mkdir -p logs

# Percorso progetto
cd "$HOME/Q-uper_Mario"

# ── Costruisci il comando di training ─────────────────────────────────────────
if [ "$MODE" = "fast" ]; then
    TRAIN_CMD="python train_fast.py --episodes $EPISODES --n-envs $N_ENVS --log-every $LOG_EVERY"
else
    TRAIN_CMD="python train.py --episodes $EPISODES --log-every $LOG_EVERY"
fi

# Aggiungi resume se specificato
if [ -n "$RESUME" ]; then
    TRAIN_CMD="$TRAIN_CMD --resume $RESUME"
fi

# Passa eventuali argomenti extra da CLI
if [ $# -gt 0 ]; then
    TRAIN_CMD="$TRAIN_CMD $@"
fi

echo "Comando: $TRAIN_CMD"
echo ""
echo "Avvio training dentro Apptainer..."
echo ""

# ── Esecuzione dentro container Apptainer ─────────────────────────────────────
# PYTORCH_CUDA_ALLOC_CONF aiuta a evitare frammentazione VRAM sulla L40S troncata
apptainer run --nv \
    --env PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8 \
    /shared/sifs/latest.sif \
    $TRAIN_CMD

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║           ✅ Training completato!             ║"
echo "║  $(date)"
echo "╚══════════════════════════════════════════════╝"
