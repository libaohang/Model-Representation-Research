# The linear probe both halves of the project use, so a difference between the diffusion model and the
# transformer comes from the models and not from how they were probed
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# weight penalties tried for the linear probe, strongest first; the best one differs by cell
# (large image sets want almost none, rare attributes at 512-dimensional sites want much more)
LINEAR_L2S = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5]


def makeLinearProbe(inputDim):
    return nn.Linear(inputDim, 1)


# full-batch logistic regression solved with L-BFGS from zero weights: no learning rate, epoch count or
# stopping rule to tune, and the same answer on every run
def _trainLinear(X, Y, l2):
    X, Y = X.double(), Y.double()
    probe = makeLinearProbe(X.size(1)).to(X.device).double()
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.LBFGS(probe.parameters(), max_iter=1000, history_size=20, tolerance_grad=1e-6,
                                  tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(probe(X).squeeze(1), Y) + 0.5 * l2 * probe.weight.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return probe


@torch.no_grad()
def evaluate(probe, X, Y):
    # the linear probe is trained in double precision, the MLP in single
    logits = probe(X.to(next(probe.parameters()).dtype)).squeeze(1)
    return ((logits > 0) == (Y > 0.5)).float().mean().item()


# linear probe for the grid: the L2 penalty is chosen on probe val, and the chosen probe is scored on probe test;
# returnProbe also hands back the chosen probe, for scoring other groups and reading its weights
def trainSelectedLinear(data, returnProbe=False):
    trainX, trainY = data["PROBE_TRAIN_X"], data["PROBE_TRAIN_Y"]
    best = None
    for l2 in LINEAR_L2S:
        probe = _trainLinear(trainX, trainY, l2)
        valAcc = evaluate(probe, data["PROBE_VAL_X"], data["PROBE_VAL_Y"])
        # strict comparison, so ties go to the stronger penalty
        if(best is None or valAcc > best[0]):
            best = (valAcc, l2, probe)

    valAcc, l2, probe = best
    trainAcc = evaluate(probe, trainX, trainY)
    testAcc = evaluate(probe, data["PROBE_TEST_X"], data["PROBE_TEST_Y"])
    result = {"testAcc": testAcc, "valAcc": valAcc, "trainAcc": trainAcc, "gap": trainAcc - testAcc,
              "l2": l2, "nTrain": trainX.size(0)}
    return (result, probe) if returnProbe else result


@torch.no_grad()
def heldOutMetrics(probe, X, Y):
    # both keep separating layers after accuracy reaches 100%. Log loss is the plain cross-entropy, without the
    # penalty. The margin is the logit signed toward the true label; with one logit this equals the old two-logit
    # probe's "true class minus other class" score
    logits = probe(X.to(next(probe.parameters()).dtype)).squeeze(1)
    Y = Y.to(logits.dtype)
    return {
        "logLoss": F.binary_cross_entropy_with_logits(logits, Y).item(),
        "margin": ((2 * Y - 1) * logits).mean().item(),
    }


def labelsToTorch(Y):
    # labels become 0.0 / 1.0, as binary cross-entropy wants
    return torch.from_numpy(np.asarray(Y, dtype=np.float64))


def toTorch(X, Y):
    # features stay in their own precision (the probe casts to double)
    return torch.from_numpy(np.ascontiguousarray(X)), labelsToTorch(Y)
