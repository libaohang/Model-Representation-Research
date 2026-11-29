import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "diffusion_model"))
# the repo root, for the probe code shared with the transformer experiments
sys.path.insert(0, str(ROOT.parent))

import torch
import torch.nn.functional as F
from torch import nn

from probes.probe_data import loadFeatures, makeProbeData
# the linear probe lives in common/ so the transformer experiments run the same code; re-exported here for
# probe_grid.py and confound_grid.py
from common.linear_probe import LINEAR_L2S, _trainLinear, evaluate, trainSelectedLinear

PROBE_WIDTHS = [32, 64, 128, 256]
WEIGHT_DECAYS = [0.0, 1e-2, 1e-1, 1.0]

MLP_EPOCHS = 60


def makeProbe(inputDim, hiddenWidth=None):
    if(hiddenWidth is None):
        return nn.Linear(inputDim, 1)
    return nn.Sequential(nn.Linear(inputDim, hiddenWidth), nn.GELU(), nn.Linear(hiddenWidth, 1))


# fixed number of epochs with no early stopping, so every run gets the same budget
def _trainMLP(probe, X, Y, weightDecay, epochs, batchSize, lr):
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weightDecay)
    n = X.size(0)
    for _ in range(epochs):
        indices = torch.randperm(n, device=X.device)
        for start in range(0, n, batchSize):
            batch = indices[start:start + batchSize]
            loss = F.binary_cross_entropy_with_logits(probe(X[batch]).squeeze(1), Y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


# one probe with one regularization value: the L2 penalty for the linear probe (hiddenWidth=None),
# AdamW weight decay for the MLP
def trainProbe(data, hiddenWidth=None, regularization=0.0, evalSplit="TEST", epochs=MLP_EPOCHS, batchSize=256, lr=1e-3, seed=0):
    trainX, trainY = data["PROBE_TRAIN_X"], data["PROBE_TRAIN_Y"]

    if(hiddenWidth is None):
        probe = _trainLinear(trainX, trainY, regularization)
    else:
        torch.manual_seed(seed)
        probe = makeProbe(trainX.size(1), hiddenWidth).to(trainX.device)
        _trainMLP(probe, trainX, trainY, regularization, epochs, batchSize, lr)

    trainAcc = evaluate(probe, trainX, trainY)
    evalAcc = evaluate(probe, data[f"PROBE_{evalSplit}_X"], data[f"PROBE_{evalSplit}_Y"])

    return {
        "evalAcc": evalAcc,
        "trainAcc": trainAcc,
        # accuracy the probe gains on images it was trained on: its memorization
        "gap": trainAcc - evalAcc,
        "nTrain": trainX.size(0),
        "regularization": regularization,
    }


def _probeName(hiddenWidth):
    return "linear" if hiddenWidth is None else f"mlp{hiddenWidth}"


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
