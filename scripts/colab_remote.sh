#!/usr/bin/env bash
# Runs on a Colab VM (uploaded and started by the `colab` CLI from a local machine).
# Unpacks the project, installs it, downloads Sen1Floods11, and runs experiments.
# Progress of a full run: /content/runs/batch.log
#
#   bash colab_remote.sh smoke   # data download + 2-epoch pipeline check on 6 chips, foreground
#   bash colab_remote.sh full    # DEM preparation + every experiment in configs/plan.yaml, detached
set -euo pipefail

MODE="${1:-smoke}"
cd /content
rm -rf repo && mkdir repo && tar -xzf sarflood.tar.gz -C repo
pip install -q -e /content/repo 2>&1 | tail -n 2
export SARFLOOD_DATA_DIR=/content/data/sen1floods11
mkdir -p /content/runs
cd /content/repo
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sarflood-download

if [ "$MODE" = "smoke" ]; then
  sarflood-train --config configs/smoke.yaml --output-root /content/smoke_runs --keep-model
else
  nohup bash -c "sarflood-dem; sarflood-batch --output-root /content/runs; \
    echo 'BATCH DONE (wrapper)'" > /content/runs/batch.log 2>&1 &
  echo "started batch, pid $!"
fi
