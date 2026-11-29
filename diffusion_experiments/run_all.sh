#!/usr/bin/env bash
# Runs every diffusion stage in the README's order and stops at the first failure.
#
#   ./run_all.sh          all stages
#   ./run_all.sh 8        resume from stage 8 (stages are numbered in the list below)
#
# Uses the `python` on PATH (activate the venv first) or $PYTHON. Each stage's output goes to logs/<nn>_<script>.log;
# the terminal and logs/run_all.log get one line per stage with its start time and duration.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
START=${1:-1}

STAGES=(
    probes/extract_features.py          # 1  features and labels.pt for every timestep and site
    probes/probe_training.py            # 2  linear vs MLP probe choice -> results/probe_choice.txt
    experiments/probe_grid.py           # 3  experiment 1 grid
    experiments/analyze_grid.py         # 4  experiment 1 figures
    experiments/baselines.py            # 5  experiment 2: random-weight and pixel features, then their grids
    experiments/analyze_baselines.py    # 6  experiment 2 figures
    probes/attribute_correlation.py     # 7  experiment 3: choose attribute pairs
    experiments/confound_grid.py        # 8  experiment 3 grid (about 2.5 h)
    experiments/conflict_images.py      # 9  experiment 3 label check
    experiments/analyze_confound.py     # 10 experiment 3 figures
)

# fail now rather than hours in
CHECKPOINT=diffusion_model/CelebAcheckpoints/ckpt_step_229407_ema_fp16.pt
if [[ ! -f $CHECKPOINT ]]; then
    echo "missing $CHECKPOINT: download it from the link in diffusion_model/CelebAcheckpoints/Download link.txt" >&2
    exit 1
fi
if ! "$PYTHON" -c "import torch, sys; sys.exit(not torch.cuda.is_available())"; then
    echo "$PYTHON has no CUDA torch; the extraction and grids would run on the CPU for days" >&2
    exit 1
fi
if [[ -d data/features_random || -d data/features_random_seed1 || -f data/features_pixels/pixels.pt ]]; then
    echo "note: baselines.py reuses the random-weight and pixel features already in data/; delete them to re-extract"
fi

mkdir -p logs results
for i in "${!STAGES[@]}"; do
    n=$((i + 1))
    (( n < START )) && continue
    script=${STAGES[$i]}
    log=logs/$(printf "%02d" "$n")_$(basename "$script" .py).log
    echo "[$(date "+%F %T")] stage $n/${#STAGES[@]}: $script  (log: $log)" | tee -a logs/run_all.log
    began=$SECONDS
    if ! "$PYTHON" -u "$script" > "$log" 2>&1; then
        echo "[$(date "+%F %T")] stage $n FAILED; last lines of $log:" | tee -a logs/run_all.log
        tail -n 20 "$log"
        echo "fix it, then resume with: ./run_all.sh $n"
        exit 1
    fi
    elapsed=$((SECONDS - began))
    printf "    done in %dh %02dm %02ds\n" $((elapsed / 3600)) $((elapsed % 3600 / 60)) $((elapsed % 60)) | tee -a logs/run_all.log
done
echo "[$(date "+%F %T")] all stages done" | tee -a logs/run_all.log
