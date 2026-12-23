#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
conda create -n tangram python=3.10 pip -y
conda run -n tangram python -m pip install -r requirements.txt
conda run -n tangram python -m pip check
echo "Activate with: conda activate tangram"
