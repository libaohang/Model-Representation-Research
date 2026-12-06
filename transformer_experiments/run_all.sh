#!/usr/bin/env bash
# Runs every transformer stage in the README's order and stops at the first failure.
#
#   ./run_all.sh          all stages
#   ./run_all.sh 4        resume from stage 4 (1 dataset, 2 train the GPTs, 3 probe choice, 4 probes, 5 figures)
#   SEEDS="0 1" ./run_all.sh    train fewer seeds (probe_epochs.py uses every seed it finds)
#
# Uses the `python` on PATH (activate the venv first) or $PYTHON. Training output goes to results/train_seed<s>.log,
# as in the README; the other stages log to logs/<n>_<stage>.log. The terminal and logs/run_all.log get one line per
# stage with its start time and duration.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python}
START=${1:-1}
SEEDS=${SEEDS:-"0 1 2 3 4"}

# make_dataset uses a relative import and a relative data/ path, so it runs as a module from this folder
stage1() { "$PYTHON" -u -m dataset.make_dataset > logs/1_dataset.log 2>&1; }
# about 17 min per seed
stage2() {
    for s in $SEEDS; do
        echo "    seed $s  (log: results/train_seed$s.log)"
        # set -e is off inside a function called from `if`, so each seed checks its own status
        "$PYTHON" -u training/train_gpt.py --seed "$s" > "results/train_seed$s.log" 2>&1 || return 1
    done
}
# linear vs MLP pilot on seed 0, epoch 1 (about 32 min); nothing reads its output, so it is skipped without seed 0
stage3() {
    if [[ ! -f models/model_32dim_4heads/seed0/GPT_1epochs.npz ]]; then
        echo "    skipped: seed 0 is not trained"
        return 0
    fi
    "$PYTHON" -u probes/probe_choice.py --seed 0 --epoch 1 > logs/3_probe_choice.log 2>&1
}
# about 10.5 min per seed
stage4() { "$PYTHON" -u experiments/probe_epochs.py > logs/4_probes.log 2>&1; }
stage5() { "$PYTHON" -u experiments/analyze_epochs.py > logs/5_figures.log 2>&1; }
NAMES=("dataset" "train the GPTs (seeds: $SEEDS)" "probe choice (linear vs MLP)" "probe every checkpoint" "figures")

mkdir -p logs results
for n in 1 2 3 4 5; do
    (( n < START )) && continue
    echo "[$(date "+%F %T")] stage $n/5: ${NAMES[$((n - 1))]}" | tee -a logs/run_all.log
    began=$SECONDS
    if ! "stage$n"; then
        echo "[$(date "+%F %T")] stage $n FAILED; see its log above or in logs/" | tee -a logs/run_all.log
        echo "fix it, then resume with: ./run_all.sh $n"
        exit 1
    fi
    elapsed=$((SECONDS - began))
    printf "    done in %dh %02dm %02ds\n" $((elapsed / 3600)) $((elapsed % 3600 / 60)) $((elapsed % 60)) | tee -a logs/run_all.log
done
echo "[$(date "+%F %T")] all stages done" | tee -a logs/run_all.log
