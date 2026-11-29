import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "transformer_model"))

from probes.make_control import PROBE_LAYERS, loadData, loadModel, extractStates, fitAndScore, printTable, checkpointArgs
from experiments.make_data import makeProbeData, printSplitSizes


# One singular/plural probe, trained on probe train with L2 chosen on all of probe val, scored on all of probe test
# ("normal") and on its two parts: sentences whose last attractor mismatches the subject's number, and the rest
def fitMismatch(states):
    data = makeProbeData(states)
    return fitAndScore(data, {group.lower(): (data[f"PROBE_TEST_X{suffix}"], data[f"PROBE_TEST_Y{suffix}"])
                              for group, suffix in (("normal", ""), ("mismatch", "_MISMATCH"), ("rest", "_REST"))})


if __name__ == "__main__":
    args = checkpointArgs("Attractor-mismatch probe at every layer of one GPT checkpoint")
    printSplitSizes()
    model = loadModel(args.seed, args.epoch)
    results = [(layer, fitMismatch(extractStates(model, layer, loadData()))) for layer in PROBE_LAYERS]
    printTable(f"Attractor mismatch, seed {args.seed}, epoch {args.epoch}", results, ["normal", "mismatch", "rest"])
    print("\nrest - mismatch test accuracy by layer: " +
          "  ".join(f"L{layer} {rows['rest']['testAcc'] - rows['mismatch']['testAcc']:+.4f}" for layer, rows in results))
