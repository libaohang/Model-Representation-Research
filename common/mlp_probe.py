# The MLP probes of the linear-vs-MLP pilots. Both halves of the project train them with this code, so the two
# pilots differ only in the features they probe
import torch
import torch.nn.functional as F
from torch import nn

from common.linear_probe import _trainLinear, evaluate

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
        # accuracy the probe gains on examples it was trained on: its memorization
        "gap": trainAcc - evalAcc,
        "nTrain": trainX.size(0),
        "regularization": regularization,
        "probe": probe,
    }


def probeName(hiddenWidth):
    return "linear" if hiddenWidth is None else f"mlp{hiddenWidth}"
