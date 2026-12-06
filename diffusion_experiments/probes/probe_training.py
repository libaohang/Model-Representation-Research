import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diffusion_model"))
# the repo root, for the probe code shared with the transformer experiments
sys.path.insert(0, str(ROOT.parent))

import torch

from probes.probe_data import loadFeatures, makeProbeData
# the linear and MLP probes live in common/ so the transformer experiments run the same code; re-exported here
# for probe_grid.py and confound_grid.py
from common.linear_probe import LINEAR_L2S, _trainLinear, evaluate, trainSelectedLinear
from common.mlp_probe import PROBE_WIDTHS, WEIGHT_DECAYS, MLP_EPOCHS, makeProbe, _trainMLP, trainProbe
from common.mlp_probe import probeName as _probeName


HEADER = f"{'Site':<6} {'Probe':<8} {'reg':>6} {'trainAcc':>9} {'valAcc':>8} {'gap':>8}"


def _printRow(site, hiddenWidth, r):
    print(f"{site:<6} {_probeName(hiddenWidth):<8} {r['regularization']:>6g} {r['trainAcc']:>9.4f} {r['evalAcc']:>8.4f} {r['gap']:>8.4f}")


# every probe and regularization value on probe val (probe test stays untouched for the grid),
# then each probe at its best regularization, where the gap column shows how much it memorizes
def compareProbes(features, attribute, sites, widths, device):
    nTrain = None
    best = []
    print(f"\n{attribute}, t=100: all settings")
    print(HEADER)
    for site in sites:
        data = makeProbeData(features, attribute, site, device)
        for hiddenWidth in [None] + widths:
            results = []
            for regularization in (LINEAR_L2S if hiddenWidth is None else WEIGHT_DECAYS):
                results.append(trainProbe(data, hiddenWidth, regularization, evalSplit="VAL"))
                _printRow(site, hiddenWidth, results[-1])
            best.append((site, hiddenWidth, max(results, key=lambda r: r["evalAcc"])))
            nTrain = results[-1]["nTrain"]

    print(f"\n{attribute}, t=100: each probe at its best regularization ({nTrain} training images)")
    print(HEADER)
    for site, hiddenWidth, result in best:
        _printRow(site, hiddenWidth, result)


# the linear-vs-MLP pilot behind the grid's choice of probe; its tables are also saved to this file
CHOICE_PATH = ROOT / "results" / "probe_choice.txt"


# writes to the terminal and the results file at once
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
    from contextlib import redirect_stdout
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHOICE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CHOICE_PATH, "w") as file, redirect_stdout(_Tee(sys.stdout, file)):
        print(f"device: {device.type}")
        features = loadFeatures(100)
        compareProbes(features, "Smiling", ["mid", "up1", "up2"], PROBE_WIDTHS, device)
        # few balanced images at 512-dimensional sites is where memorization is most likely
        compareProbes(features, "Eyeglasses", ["mid", "up1"], PROBE_WIDTHS, device)
