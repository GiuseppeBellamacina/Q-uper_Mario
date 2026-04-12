#!/bin/bash
# ============================================================================
# Setup una-tantum per il cluster DMI — Q-uper Mario
#
# Uso (dal login node):
#   cd ~/Q-uper_Mario
#   bash cluster/setup.sh
#
# Lo script rilancia se stesso dentro srun + Apptainer automaticamente.
# ============================================================================

# ── 0. Auto-rilancio dentro srun + Apptainer se siamo sul login node ─────────
if [ -z "$APPTAINER_CONTAINER" ]; then
    echo "🚀 Login node rilevato → rilancio inside srun + Apptainer..."
    ACCOUNT="${SLURM_ACCOUNT:-dl-course-q2}"
    exec srun --account "$ACCOUNT" --partition "$ACCOUNT" --qos gpu-xlarge \
         --gres=gpu:1 --gres=shard:21504 --mem=48G --cpus-per-task=8 \
         apptainer run --nv /shared/sifs/latest.sif \
         bash "$0" "$@"
fi

set -e

echo "╔══════════════════════════════════════════════╗"
echo "║   Q-UPER MARIO — CLUSTER SETUP (DMI UniCT)   ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# ── 1. Verifica GPU ──────────────────────────────────────────────────────────
echo "🔍 Rilevamento GPU..."

# Trova il comando python disponibile
if command -v python3 &>/dev/null; then
    PY=python3
elif command -v python &>/dev/null; then
    PY=python
else
    echo "❌ Python non trovato nel container!"
    exit 1
fi
echo "   Python: $($PY --version 2>&1)"

GPU_INFO=$($PY -c "
import torch
print(f'  PyTorch:        {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability()
    vram = torch.cuda.get_device_properties(0).total_mem / 1e9
    print(f'  GPU: {name} (CC {cc[0]}.{cc[1]}, {vram:.1f} GB)')
    print(f'CC_MAJOR={cc[0]}')
else:
    print('  GPU: NESSUNA GPU rilevata')
    print('CC_MAJOR=0')
") || { echo "❌ Errore nel rilevamento GPU"; exit 1; }

echo "$GPU_INFO" | grep -v CC_MAJOR
CC_MAJOR=$(echo "$GPU_INFO" | grep CC_MAJOR | cut -d= -f2)

# ── 2. Installa dipendenze dal pyproject.toml ─────────────────────────────────
echo ""
echo "📦 Installazione dipendenze..."

# gym-super-mario-bros richiede pacchetti di sistema per il rendering
# Sul cluster headless non servono display, ma le librerie devono esserci
pip install --user -e .

# ── 3. Verifica installazione ─────────────────────────────────────────────────
echo ""
echo "🔍 Verifica installazione..."
$PY -c "
import torch, numpy, gym
print(f'  PyTorch:      {torch.__version__}')
print(f'  NumPy:        {numpy.__version__}')
print(f'  Gym:          {gym.__version__}')
try:
    import gym_super_mario_bros
    print(f'  Mario:        {gym_super_mario_bros.__version__}')
except Exception as e:
    print(f'  Mario:        ❌ {e}')
try:
    import nes_py
    print(f'  nes-py:       OK')
except Exception as e:
    print(f'  nes-py:       ❌ {e}')
try:
    from torchrl.data import TensorDictReplayBuffer
    print(f'  TorchRL:      OK')
except Exception as e:
    print(f'  TorchRL:      ❌ {e}')
try:
    from tensordict import TensorDict
    print(f'  TensorDict:   OK')
except Exception as e:
    print(f'  TensorDict:   ❌ {e}')
print()
if torch.cuda.is_available():
    print(f'  Device:       {torch.cuda.get_device_name(0)}')
    print(f'  VRAM:         {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB')
else:
    print(f'  Device:       CPU (no GPU)')
"

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║             ✅ Setup completato!              ║"
echo "╚══════════════════════════════════════════════╝"
echo ""
echo "Prossimi passi:"
echo "  1. Modifica cluster/train.sh con la tua queue, email e QoS"
echo "  2. Lancia:  sbatch cluster/train.sh"
echo "  3. Monitora: tail -f logs/slurm-train-<JOB_ID>.log"
