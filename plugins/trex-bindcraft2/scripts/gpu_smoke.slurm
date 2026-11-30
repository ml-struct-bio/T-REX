#!/usr/bin/env bash
# BindCraft2 plug-in GPU smoke for backend a8d0f200, not the pinned v1.0.4 release; paths are placeholders. Pass --account/--partition to sbatch.
#SBATCH --job-name=trex-bc2-plugin-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00

set -uo pipefail
bc2_plugin_root=/path/to/host/plugins/trex-bindcraft2
bc2_extensible_root=/path/to/host
bc2_claude_root=/path/to/alternate-host
bc2_results=/path/to/results/bindcraft2_plugin_validation/gpu_${SLURM_JOB_ID:?}
export TREX_BINDCRAFT2_REPO=/path/to/trex_plugin_backends/BindCraft2-a8d0f200
export TREX_BINDCRAFT2_PYTHON=/path/to/trex_plugin_backends/BindCraft2-a8d0f200/.venv/bin/python
export TREX_BINDCRAFT2_AF2_PARAMS=/path/to/assets/checkpoints/af2
export TREX_BACKEND_PLUGINS=trex_bindcraft2.adapter:create_adapter
export TREX_DISABLE_ENTRYPOINT_BACKENDS=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TREX_COMPLEXA_PYTHON=/path/to/trex_backends/complexa/.venv/bin/python
export TREX_LEGACY_COMPLEXA_REPO=/path/to/trex_backends/complexa
bc2_failed=0
for bc2_mode in specified unconstrained; do
  if [[ "$bc2_mode" == specified ]]; then
    bc2_host_root="$bc2_extensible_root"
  else
    bc2_host_root="$bc2_claude_root"
  fi
  export TREX_REPO_ROOT="$bc2_host_root"
  export PYTHONPATH="$bc2_plugin_root/src:$bc2_host_root"
  "$bc2_host_root/.venv/bin/python" "$bc2_plugin_root/scripts/gpu_smoke.py" \
    --host-root "$bc2_host_root" --output-root "$bc2_results/$bc2_mode" \
    --mode "$bc2_mode" --generation-seconds 1350 --refilter-seconds 300 || bc2_failed=1
done
exit "$bc2_failed"
