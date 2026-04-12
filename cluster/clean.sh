#!/bin/bash
# ============================================================================
# Pulizia workspace sul cluster DMI — Q-uper Mario
#
# Uso:
#   bash cluster/clean.sh          # dry-run (mostra cosa cancellerebbe)
#   bash cluster/clean.sh --force  # cancella davvero
# ============================================================================

set -e
cd "$HOME/Q-uper_Mario"

FORCE=0
if [ "$1" = "--force" ]; then
    FORCE=1
fi

if [ "$FORCE" = "0" ]; then
    echo "=== DRY RUN — aggiungi --force per cancellare davvero ==="
    echo ""
    CMD="echo [DRY] rm -rf"
else
    CMD="rm -rf"
fi

echo "Pulizia workspace: $PWD"
echo ""

# ── Svuota checkpoints/ ──────────────────────────────────────────────────────
echo "[1/5] checkpoints/ (modelli salvati)"
if [ -d "checkpoints" ]; then
    $CMD checkpoints/*
fi

# ── Svuota eval_results/ ─────────────────────────────────────────────────────
echo "[2/5] eval_results/ (risultati evaluation)"
if [ -d "eval_results" ]; then
    $CMD eval_results/*
fi

# ── Svuota logs/ (SLURM log) ─────────────────────────────────────────────────
echo "[3/5] logs/ (SLURM output)"
if [ -d "logs" ]; then
    $CMD logs/*
fi

# ── Cache Python ─────────────────────────────────────────────────────────────
echo "[4/5] __pycache__/"
find . -type d -name "__pycache__" -print -exec $CMD {} + 2>/dev/null || true

# ── File generati (video, plot) ──────────────────────────────────────────────
echo "[5/5] File generati (*.mp4, *.gif)"
find . -maxdepth 1 -name "*.mp4" -o -name "*.gif" 2>/dev/null | while read f; do
    $CMD "$f"
done

echo ""
if [ "$FORCE" = "0" ]; then
    echo "=== Nessun file cancellato (dry-run). Usa: bash cluster/clean.sh --force ==="
else
    echo "Pulizia completata."
fi
