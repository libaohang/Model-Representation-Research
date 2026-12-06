import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "transformer_model"))
sys.path.insert(0, str(ROOT.parent))

from contextlib import redirect_stdout

from probes.make_control import (PROBE_LAYERS, loadData, loadModel, extractStates, makeProbeData, withLabels,
                                 checkpointArgs)
from common.linear_probe import LINEAR_L2S, evaluate
from common.mlp_probe import PROBE_WIDTHS, WEIGHT_DECAYS, trainProbe, probeName

# The linear-vs-MLP pilot behind the choice of a linear probe, run with the same probe code as the diffusion pilot
# (diffusion_experiments/probes/probe_training.py). Each probe is fitted on probe train for the real singular/plural
# labels and for the control task (a fixed random label per noun form, Hewitt & Liang 2019). Every regularization
# value is scored on probe val, the best one per probe is kept, and only that probe is scored on probe test.
# Selectivity = normal test accuracy - control test accuracy: a probe that fits the control task well can memorize
# noun identities, so its normal accuracy says less about the representation.
CHOICE_PATH = ROOT / "results" / "probe_choice.txt"
TASKS = {"normal": "", "control": "_CONTROL"}

HEADER = f"{'Layer':<6} {'task':<8} {'Probe':<8} {'reg':>6} {'trainAcc':>9} {'valAcc':>8} {'gap':>8}"


def _printRow(layer, task, hiddenWidth, r):
    print(f"{layer:<6} {task:<8} {probeName(hiddenWidth):<8} {r['regularization']:>6g} {r['trainAcc']:>9.4f} "
          f"{r['evalAcc']:>8.4f} {r['gap']:>8.4f}")


# every probe and regularization value for one task at one layer; returns each probe at its best regularization
def compareProbes(data, layer, task):
    best = {}
    for hiddenWidth in [None] + PROBE_WIDTHS:
        results = []
        for regularization in (LINEAR_L2S if hiddenWidth is None else WEIGHT_DECAYS):
            results.append(trainProbe(data, hiddenWidth, regularization, evalSplit="VAL"))
            _printRow(layer, task, hiddenWidth, results[-1])
        # strict max keeps the first of tied values, as in the diffusion pilot
        chosen = max(results, key=lambda r: r["evalAcc"])
        chosen["testAcc"] = evaluate(chosen["probe"], data["PROBE_TEST_X"], data["PROBE_TEST_Y"])
        best[hiddenWidth] = chosen
    return best


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


if __name__ == "__main__":
    args = checkpointArgs("Linear vs MLP probes at every layer of one GPT checkpoint")
    model = loadModel(args.seed, args.epoch)
    summary = []
    CHOICE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHOICE_PATH, "w") as file, redirect_stdout(_Tee(sys.stdout, file)):
        print(f"Seed {args.seed}, epoch {args.epoch}: all settings, scored on probe val")
        print(HEADER)
        for layer in PROBE_LAYERS:
            data = makeProbeData(extractStates(model, layer, loadData()))
            best = {task: compareProbes(withLabels(data, suffix), layer, task) for task, suffix in TASKS.items()}
            summary.append((layer, best))

        print(f"\nSeed {args.seed}, epoch {args.epoch}: each probe at its best regularization "
              f"({best['normal'][None]['nTrain']} training sentences); gap = train - val")
        print(f"{'Layer':<6} {'Probe':<8} {'normReg':>7} {'normTrain':>9} {'normVal':>8} {'normTest':>8} {'normGap':>8} "
              f"{'ctrlReg':>7} {'ctrlTrain':>9} {'ctrlVal':>8} {'ctrlTest':>8} {'ctrlGap':>8} {'select':>8}")
        for layer, best in summary:
            for hiddenWidth in [None] + PROBE_WIDTHS:
                n, c = best["normal"][hiddenWidth], best["control"][hiddenWidth]
                print(f"{layer:<6} {probeName(hiddenWidth):<8} {n['regularization']:>7g} {n['trainAcc']:>9.4f} "
                      f"{n['evalAcc']:>8.4f} {n['testAcc']:>8.4f} {n['gap']:>8.4f} {c['regularization']:>7g} "
                      f"{c['trainAcc']:>9.4f} {c['evalAcc']:>8.4f} {c['testAcc']:>8.4f} {c['gap']:>8.4f} "
                      f"{n['testAcc'] - c['testAcc']:>8.4f}")
