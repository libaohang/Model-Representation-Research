import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "transformer_model"))

import csv
import re

from probes.make_control import (MODEL_DIR, PROBE_LAYERS, RESULT_COLUMNS, checkpointPath, loadData, loadModel,
                                 extractStates)
from probes.control_task import fitControl
from experiments.make_data import loadNonceData, printSplitSizes
from experiments.attractor_mismatch import fitMismatch
from experiments.nonce import fitNonce

RESULTS_DIR = ROOT / "results"
PROBE_PATH = RESULTS_DIR / "probe_by_epoch.csv"
LM_PATH = RESULTS_DIR / "lm_by_epoch.csv"
EPOCHS = list(range(7))
CONDITIONS = ["normal", "mismatch", "rest", "nonce", "control"]
COLUMNS = ["seed", "epoch", "layer", "condition"] + RESULT_COLUMNS


def findSeeds():
    seeds = sorted(int(m.group(1)) for d in MODEL_DIR.iterdir() if (m := re.fullmatch(r"seed(\d+)", d.name)))
    for seed in seeds:
        missing = [e for e in EPOCHS if not checkpointPath(seed, e).exists()]
        assert not missing, f"seed {seed} is missing epochs {missing}; finish its training first"
    return seeds


# train_gpt.py writes one file per seed so seeds can train in parallel; the analysis reads one file
def mergeLMResults(seeds):
    rows = []
    for seed in seeds:
        with open(RESULTS_DIR / f"lm_by_epoch_seed{seed}.csv", newline="") as file:
            rows += list(csv.DictReader(file))
    with open(LM_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"merged {len(rows)} rows into {LM_PATH.relative_to(ROOT)}")


def runProbes(seeds):
    datasets, nonce = loadData(), loadNonceData()
    with open(PROBE_PATH, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for seed in seeds:
            for epoch in EPOCHS:
                model = loadModel(seed, epoch)
                for layer in PROBE_LAYERS:
                    # hidden states are extracted once per (seed, epoch, layer) and shared by the probes fitted there
                    states = extractStates(model, layer, datasets)
                    rows = {**fitMismatch(states), **fitNonce(extractStates(model, layer, nonce)), **fitControl(states)}
                    for condition in CONDITIONS:
                        writer.writerow({"seed": seed, "epoch": epoch, "layer": layer, "condition": condition,
                                         **rows[condition]})
                    file.flush()
                    print(f"seed {seed} epoch {epoch} layer {layer}: " + "  ".join(
                        f"{c} {rows[c]['testAcc']:.4f}" for c in CONDITIONS))


if __name__ == "__main__":
    seeds = findSeeds()
    print(f"seeds: {seeds}")
    printSplitSizes()
    mergeLMResults(seeds)
    runProbes(seeds)
