import sys
from pathlib import Path

# transformer_experiments/, so `dataset` is importable however the script is launched
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The model files import each other by bare name (`from Layer import Layer`), so their folder must be on the path too
sys.path.insert(0, str(ROOT / "transformer_model"))
# the repo root, for the probe code shared with the diffusion experiments
sys.path.insert(0, str(ROOT.parent))

from functools import cache

import numpy as np
from GPT import GPT
from dataset.sample import load_npz
from dataset import generate
from common.linear_probe import toTorch, labelsToTorch, trainSelectedLinear, _trainLinear, evaluate, heldOutMetrics


VOCAB = ["<pad>", "<bos>", "<eos>"] + generate.VOCABULARY
wordIdx = {word: i for i, word in enumerate(VOCAB)}
padId = wordIdx["<pad>"]

NUMBER_TO_LABEL = {"singular": 0, "plural": 1}

# probe train / probe val (selects L2) / probe test (the reported number)
PROBE_FILES = {"TRAIN": "valGPT_trainProbe", "VAL": "valProbe", "TEST": "testProbe"}
PROBE_SPLITS = list(PROBE_FILES)

MODEL_DIR = ROOT / "models/model_32dim_4heads"
NUM_LAYERS = 4
# 0 = after the embeddings, k = after block k-1
PROBE_LAYERS = list(range(NUM_LAYERS + 1))


@cache
def loadCube(split):
    return load_npz(ROOT / f"data/{PROBE_FILES[split]}.npz")


def checkDataset(data):
    rows = np.arange(len(data["tokens"]))
    assert np.all(data["tokens"][rows, data["subjectPosition"]] == data["subjectTokenId"])
    # The subject token must be a known noun form
    for tokenId in np.unique(data["subjectTokenId"]):
        assert VOCAB[tokenId] in generate.NOUN_BY_FORM
    # Verb position must land on a real verb token (not <bos>, <eos>, or <pad>)
    verbTokens = data["tokens"][rows, data["verbPosition"]]
    assert np.all(verbTokens >= 3), "verb position landed on a special token"


# One row per valid sentence, anchored at the subject noun:
#   tokens                (N, 16) ids: <bos> sentence <eos> <pad>...
#   subjectPosition       (N,) index into the padded row of the subject noun
#                         (cube subject_position shifted by +1 for the <bos> prefix)
#   verbPosition          (N,) index into the padded row of the main verb
#                         (cube verb_position shifted by +1 for the <bos> prefix)
#   subjectNumber         (N,) int label: 0 = singular, 1 = plural
#   subjectTokenId        (N,) vocab id of the subject noun; used to look up its control-task label
#   lastAttractorMismatch (N,) True when the attractor closest to the verb has the opposite number
#                         (None, no attractors, counts as False)
#   verbCorrectId / verbIncorrectId  (N,) ids of the verb form that agrees / disagrees with the subject
def buildDataset(cube):
    tokens, subjectPosition, verbPosition, subjectNumber, subjectTokenId = [], [], [], [], []
    lastAttractorMismatch, verbCorrectId, verbIncorrectId = [], [], []
    for idx in np.argwhere(cube["cell_valid"]):
        cell = tuple(idx)
        for k in range(len(cube["tokens"][cell])):
            slot = cell + (k,)
            sentence = cube["tokens"][slot]
            assert 14 - len(sentence) >= 0
            padding = ["<pad>"] * (14 - len(sentence))
            # <eos> goes right after the sentence so the model learns where it ends; padding stays on the right
            padded = ["<bos>"] + sentence + ["<eos>"] + padding
            tokens.append([wordIdx[word] for word in padded])

            # Subject and verb each sit one slot later in the padded row because of <bos>
            subjPos = int(cube["subject_position"][slot]) + 1
            verbPos = int(cube["verb_position"][slot]) + 1
            subjectPosition.append(subjPos)
            verbPosition.append(verbPos)
            subjectNumber.append(NUMBER_TO_LABEL[cube["subject_number"][slot]])
            subjectTokenId.append(wordIdx[padded[subjPos]])
            lastAttractorMismatch.append(cube["last_attractor_mismatch"][slot] is True)
            verbCorrectId.append(wordIdx[cube["verb_correct"][slot]])
            verbIncorrectId.append(wordIdx[cube["verb_incorrect"][slot]])

    data = {
        "tokens": np.array(tokens),
        "subjectPosition": np.array(subjectPosition),
        "verbPosition": np.array(verbPosition),
        "subjectNumber": np.array(subjectNumber),
        "subjectTokenId": np.array(subjectTokenId),
        "lastAttractorMismatch": np.array(lastAttractorMismatch, dtype=bool),
        "verbCorrectId": np.array(verbCorrectId),
        "verbIncorrectId": np.array(verbIncorrectId),
    }
    checkDataset(data)
    return data


# probe train, val and test sentences, built once per process
@cache
def loadData():
    return {split: buildDataset(loadCube(split)) for split in PROBE_SPLITS}


# Hewitt & Liang control labels: each noun surface form in the vocab gets a
# fixed random {0, 1} label. Sorting forms before sampling makes the mapping
# deterministic across Python runs regardless of dict iteration order.
def makeControlLabels(seed):
    rng = np.random.default_rng(seed)
    labels = {}
    for form in sorted(generate.NOUN_BY_FORM.keys()):
        labels[wordIdx[form]] = int(rng.integers(0, 2))
    return labels


# Project per-row subjectTokenId through the control dict.
def applyControlLabels(data, controlLabels):
    lookup = np.full(len(VOCAB), -1, dtype=np.int64)
    for tokenId, label in controlLabels.items():
        lookup[tokenId] = label
    out = lookup[data["subjectTokenId"]]
    assert np.all(out >= 0)
    return out


def newModel():
    return GPT(vocabSize=len(VOCAB), contextLen=16, modelDim=32, numHeads=4, numLayers=NUM_LAYERS)


def checkpointPath(seed, epoch):
    return MODEL_DIR / f"seed{seed}" / f"GPT_{epoch}epochs.npz"


# epoch 0 is the untrained network saved before the first step: the random-weights baseline
def loadModel(seed, epoch):
    model = newModel()
    weights = np.load(checkpointPath(seed, epoch))
    for i, (p, _) in enumerate(model.parameters()):
        p[...] = weights[f"arr_{i}"]
    return model


# Run model.probeLayer in batches and return the full hidden-state tensor.
def makeHiddenStates(model, tokens, probeLayer, batchSize=256):
    outputs = []
    for start in range(0, len(tokens), batchSize):
        batch = tokens[start:start + batchSize]
        outputs.append(model.probeLayer(batch, probeLayer))
    return np.concatenate(outputs, axis=0)


# Slice (N, 16, D) hidden states down to (N, D) at the subject position.
def gatherSubjectStates(hidden, subjectPosition):
    return hidden[np.arange(len(hidden)), subjectPosition]


# Return the single hidden state at the token immediately before the verb,
# (N, D). This is the state the model uses to predict the verb token itself.
def gatherPreVerbState(hidden, verbPosition):
    return hidden[np.arange(len(hidden)), verbPosition - 1]


# Pre-verb states of every set in `datasets` (name -> buildDataset dict) at one layer. Extracted once per
# (seed, epoch, layer) and shared by every probe fitted there.
def extractStates(model, layer, datasets, batchSize=100):
    return {name: gatherPreVerbState(makeHiddenStates(model, data["tokens"], probeLayer=layer, batchSize=batchSize),
                                     data["verbPosition"])
            for name, data in datasets.items()}


# Standardize each feature with probe-train statistics so every split shares one transform; clamp the std to
# avoid dividing by zero on dead features. Returns the PROBE_<split>_X / _Y dict trainSelectedLinear takes.
def standardizedProbeData(states, labels):
    mean = states["TRAIN"].mean(axis=0)
    std = np.maximum(states["TRAIN"].std(axis=0), 1e-6)
    data = {}
    for split in PROBE_SPLITS:
        X = ((states[split] - mean) / std).astype(np.float32)
        data[f"PROBE_{split}_X"], data[f"PROBE_{split}_Y"] = toTorch(X, labels[split])
    return data


# Real singular/plural probe data, plus the control labels for the same rows (Hewitt & Liang 2019):
# same X, random-but-fixed per-noun-form Y, under PROBE_<split>_Y_CONTROL
def makeProbeData(states, controlSeed=1):
    datasets = loadData()
    data = standardizedProbeData(states, {split: datasets[split]["subjectNumber"] for split in PROBE_SPLITS})
    randomLabels = makeControlLabels(controlSeed)
    for split in PROBE_SPLITS:
        data[f"PROBE_{split}_Y_CONTROL"] = labelsToTorch(applyControlLabels(datasets[split], randomLabels))
    return data


# Log loss and margin depend on the L2 penalty as much as on the features: once val accuracy reaches 100%, several
# penalties tie and the strongest wins, which inflates log loss at that layer. A second probe at one fixed penalty
# gives log loss and margin that compare across layers and epochs
FIXED_L2 = 1e-4

# columns of every probe result row; testAcc, gap and the held-out metrics are for the group the row reports on.
# logLoss / margin come from the probe with the chosen L2, logLossFixedL2 / marginFixedL2 from the FIXED_L2 probe
RESULT_COLUMNS = ["testAcc", "valAcc", "trainAcc", "gap", "l2", "logLoss", "margin", "logLossFixedL2", "marginFixedL2",
                  "nTrain", "nTest"]


# Fit the probe (L2 chosen on probe val) and score it on each named test group: {name: (X, Y)}
def fitAndScore(data, groups):
    result, probe = trainSelectedLinear(data, returnProbe=True)
    fixedProbe = _trainLinear(data["PROBE_TRAIN_X"], data["PROBE_TRAIN_Y"], FIXED_L2)
    rows = {}
    for name, (X, Y) in groups.items():
        testAcc = evaluate(probe, X, Y)
        fixed = heldOutMetrics(fixedProbe, X, Y)
        rows[name] = {"testAcc": testAcc, "valAcc": result["valAcc"], "trainAcc": result["trainAcc"],
                      "gap": result["trainAcc"] - testAcc, "l2": result["l2"], **heldOutMetrics(probe, X, Y),
                      "logLossFixedL2": fixed["logLoss"], "marginFixedL2": fixed["margin"],
                      "nTrain": result["nTrain"], "nTest": len(Y)}
    return rows


def withLabels(data, suffix):
    # the same features with another set of labels, e.g. suffix "_CONTROL"
    view = {f"PROBE_{split}_X": data[f"PROBE_{split}_X"] for split in PROBE_SPLITS}
    view.update({f"PROBE_{split}_Y": data[f"PROBE_{split}_Y{suffix}"] for split in PROBE_SPLITS})
    return view


def printTable(title, rowsByLayer, conditions):
    print(f"\n=== {title} ===")
    print(f"fixed-L2 columns: a second probe at L2 = {FIXED_L2:g}")
    print(f"{'Layer':<6} {'condition':<10} " + " ".join(f"{c.replace('FixedL2', 'Fix'):>9}" for c in RESULT_COLUMNS))
    for layer, rows in rowsByLayer:
        for condition in conditions:
            r = rows[condition]
            print(f"{layer:<6} {condition:<10} " + " ".join(
                f"{r[c]:>9}" if c in ("nTrain", "nTest") else f"{r[c]:>9.4g}" if c == "l2" else f"{r[c]:>9.4f}"
                for c in RESULT_COLUMNS))


def checkpointArgs(description):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epoch", type=int, default=1)
    return parser.parse_args()
