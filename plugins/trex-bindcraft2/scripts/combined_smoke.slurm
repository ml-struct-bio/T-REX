#!/usr/bin/env bash
# BindCraft2 plug-in combined smoke for backend a8d0f200, not the pinned v1.0.4 release; paths are placeholders. Pass --account/--partition to sbatch.
#SBATCH --job-name=trex-bc2-combined-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00

set -euo pipefail
bc2_host_root=${TREX_BC2_HOST_ROOT:-/path/to/host}
bc2_plugin_root="$bc2_host_root/plugins/trex-bindcraft2"
bc2_evidence=/path/to/results/trex_diagnostics/combined_bindcraft2
bc2_results="$bc2_evidence/gpu_${SLURM_JOB_ID:?}"
bc2_expected_commit=${TREX_BC2_REVIEW_COMMIT:?Provide the reviewed commit at submission}
bc2_actual_commit=$(git -C "$bc2_host_root" rev-parse HEAD)
[[ "$bc2_actual_commit" == "$bc2_expected_commit" ]]
git -C "$bc2_host_root" diff --exit-code HEAD -- trex plugins/trex-bindcraft2
mkdir -p "$bc2_results"
git -C "$bc2_host_root" rev-parse HEAD > "$bc2_results/source_commit.txt"
export TREX_BINDCRAFT2_REPO=/path/to/trex_plugin_backends/BindCraft2-a8d0f200
export TREX_BINDCRAFT2_PYTHON="$TREX_BINDCRAFT2_REPO/.venv/bin/python"
export TREX_BINDCRAFT2_AF2_PARAMS=/path/to/assets/checkpoints/af2
export TREX_BACKEND_PLUGINS=trex_bindcraft2.adapter:create_adapter
export TREX_DISABLE_ENTRYPOINT_BACKENDS=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TREX_COMPLEXA_PYTHON=/path/to/trex_backends/complexa/.venv/bin/python
export TREX_LEGACY_COMPLEXA_REPO=/path/to/trex_backends/complexa
export TREX_AF2_PROTOCOL=af2_refold TREX_REPO_ROOT="$bc2_host_root"
export PYTHONPATH="$bc2_plugin_root/src:$bc2_host_root"
unset TREX_BINDCRAFT2_TARGET_PROFILE
bc2_replay=/path/to/results/bindcraft2_plugin_validation/gpu_SMOKE_JOB_ID/specified/archive/worker_outputs/r001_bindcraft2_bc2_smoke_specified/results
bc2_failed=0
"$bc2_host_root/.venv-review/bin/python" "$bc2_plugin_root/scripts/gpu_smoke.py" \
  --host-root "$bc2_host_root" --output-root "$bc2_results/canonical_replay" \
  --mode specified --replay "$bc2_replay" --refilter-replay --refilter-seconds 900 || bc2_failed=1
"$bc2_host_root/.venv-review/bin/python" "$bc2_plugin_root/scripts/gpu_smoke.py" \
  --host-root "$bc2_host_root" --output-root "$bc2_results/paired_native" \
  --mode paired --generation-seconds 1200 --refilter-seconds 300 || bc2_failed=1
exit "$bc2_failed"
