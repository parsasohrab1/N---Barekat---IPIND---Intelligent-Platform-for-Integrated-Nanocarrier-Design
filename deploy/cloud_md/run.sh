#!/usr/bin/env bash
# Run (or resume) the 100 ns real-MD campaign on a fresh Linux machine (Claude cloud session, GPU box, ...).
#   bash deploy/cloud_md/run.sh [NS] [SHARD]          e.g.  bash deploy/cloud_md/run.sh 100 0/2
# Safe to re-run at any time: checkpoints in $WORK resume, finished candidates are not recomputed.
set -euo pipefail
cd "$(dirname "$0")/../.."
NS="${1:-100}"; SHARD="${2:-}"
WORK="${IPIND_MD_WORK:-$PWD/md_work}"; OUT="${IPIND_MD_OUT:-$PWD/md_out}"; mkdir -p "$WORK" "$OUT"

echo "=== hardware ==="
(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "NO NVIDIA GPU visible") | tee "$OUT/hardware.txt"
echo "cpus: $(nproc)  mem: $(free -g 2>/dev/null | awk '/Mem:/{print $2" GB"}')  disk free: $(df -h . | awk 'NR==2{print $4}')" | tee -a "$OUT/hardware.txt"

echo "=== environment ==="
if [ -z "${IPIND_MD_PYTHON:-}" ]; then
  if ! command -v micromamba >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/micromamba" ]; then
    echo "installing micromamba (official https://micro.mamba.pm release)"
    mkdir -p "$HOME/.local/bin"
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME/.local" bin/micromamba
  fi
  MM="$(command -v micromamba || echo "$HOME/.local/bin/micromamba")"
  export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
  [ -d "$MAMBA_ROOT_PREFIX/envs/ipind-md" ] || "$MM" create -y -n ipind-md -f deploy/cloud_md/environment.yml
  IPIND_MD_PYTHON="$MAMBA_ROOT_PREFIX/envs/ipind-md/bin/python"
fi
export IPIND_MD_PYTHON PYTHONPATH="$PWD/src"
"$IPIND_MD_PYTHON" - <<'PY'
import openmm
names = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
print("openmm", openmm.__version__, "platforms:", names)
if "CUDA" not in names and "OpenCL" not in names:
    print("WARNING: no GPU platform -> CPU only; 100 ns will be slow (see deploy/cloud_md/README.md)")
PY

echo "=== campaign: ${NS} ns ${SHARD:+(shard $SHARD)} ==="
NAME="md_validation${SHARD:+_shard${SHARD//\//of}}.json"
exec "$IPIND_MD_PYTHON" -m ipind2.md_simulation.campaign \
  --smiles-file deploy/cloud_md/candidates.txt --ns "$NS" --platform auto \
  --work-dir "$WORK" --out "$OUT/$NAME" ${SHARD:+--shard "$SHARD"}
