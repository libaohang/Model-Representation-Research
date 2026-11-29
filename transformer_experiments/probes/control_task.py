import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "transformer_model"))

from probes.make_control import (PROBE_LAYERS, loadData, loadModel, extractStates, makeProbeData, fitAndScore,
                                 withLabels, printTable, checkpointArgs)


# Control task (Hewitt & Liang 2019): the same features with a random-but-fixed label per noun form. A linear probe
# can only fit it by memorizing noun identities, so its train-test gap shows how much a probe of this size can
# memorize at this layer. Replaces the old selectivity (normal - control accuracy), as on the diffusion side.
def fitControl(states):
    data = makeProbeData(states)
    return fitAndScore(withLabels(data, "_CONTROL"),
                       {"control": (data["PROBE_TEST_X"], data["PROBE_TEST_Y_CONTROL"])})


if __name__ == "__main__":
    args = checkpointArgs("Control-task probe at every layer of one GPT checkpoint")
    model = loadModel(args.seed, args.epoch)
    results = []
    for layer in PROBE_LAYERS:
        states = extractStates(model, layer, loadData())
        data = makeProbeData(states)
        rows = fitAndScore(data, {"normal": (data["PROBE_TEST_X"], data["PROBE_TEST_Y"])})
        rows.update(fitControl(states))
        results.append((layer, rows))
    printTable(f"Normal and control probes, seed {args.seed}, epoch {args.epoch}", results, ["normal", "control"])
