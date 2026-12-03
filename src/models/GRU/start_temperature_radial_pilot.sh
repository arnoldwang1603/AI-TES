#!/usr/bin/env bash
# Upload an isolated copy and start both validation pilots on Cymaker.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

tar -cf - radial1d_model.py \
    src/models/GRU/run_fix_ablation.py \
    src/models/GRU/run_temperature_radial_pilot.py \
    src/models/GRU/tes_gru/*.py |
    ssh cymaker@128.195.151.226 '
        set -eu
        pilot_root=/home/cymaker/Jacob/temperature-radial-pilot-20261202
        pilot_dir="$pilot_root/src/models/GRU"
        pilot_session=jacob-radial-pilots
        if tmux has-session -t "=$pilot_session" 2>/dev/null; then
            echo "Pilot session already exists. Check $pilot_root/pilot.log"
            exit 1
        fi
        test -r /home/cymaker/Jacob/AI-TES/src/models/GRU/split_manifests/temperature_corrected20261112_stratified20_seed42.json
        test -d /home/cymaker/Jacob/data_temp_corrected_2026-11-12/training_data
        mkdir -p "$pilot_root"
        tar -xf - -C "$pilot_root"
        tmux new-session -d -s "$pilot_session" -c "$pilot_dir" \
            "python3 -u run_temperature_radial_pilot.py >> $pilot_root/pilot.log 2>&1"
        echo "Launched $pilot_session. Log: $pilot_root/pilot.log"
    '
