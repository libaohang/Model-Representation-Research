import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "transformer_model"))

import random
from functools import cache

import numpy as np
from probes.make_control import (
    wordIdx,
    NUMBER_TO_LABEL,
    PROBE_SPLITS,
    loadCube,
    loadData,
    checkDataset,
    standardizedProbeData,
)
from dataset.generate import make_nonce

# one make_nonce seed per probe split, so the three nonce sets draw different nonce words
NONCE_SEEDS = {"TRAIN": 0, "VAL": 1, "TEST": 2}


# Mirror of buildDataset that calls make_nonce on each record before padding.
# Also captures per-row verb_correct/verb_incorrect token ids so the LM can be
# evaluated at the pre-verb position without re-running make_nonce.
def buildNonceData(cube, seed):
    rng = random.Random(seed)
    tokens, subjectPosition, verbPosition, subjectNumber = [], [], [], []
    subjectTokenId, lastAttractorMismatch = [], []
    verbCorrectId, verbIncorrectId = [], []
    for idx in np.argwhere(cube["cell_valid"]):
        cell = tuple(idx)
        for k in range(len(cube["tokens"][cell])):
            slot = cell + (k,)
            orig = cube["tokens"][slot]
            subjPosRaw = int(cube["subject_position"][slot])
            verbPosRaw = int(cube["verb_position"][slot])
            subjNum = cube["subject_number"][slot]

            rec = {
                "tokens": list(orig),
                "content_tags": list(cube["content_tags"][slot]),
                "verb_position": verbPosRaw,
                "subject_number": subjNum,
                # Carried through dict(record) in make_nonce. Overwritten if the
                # main verb is successfully swapped; otherwise the originals
                # still agree with the (unchanged) token at verb_position.
                "verb_correct": cube["verb_correct"][slot],
                "verb_incorrect": cube["verb_incorrect"][slot],
            }
            nonceRec = make_nonce(rec, rng)
            sentence = nonceRec["tokens"]

            assert 14 - len(sentence) >= 0
            padding = ["<pad>"] * (14 - len(sentence))
            padded = ["<bos>"] + sentence + ["<eos>"] + padding
            tokens.append([wordIdx[word] for word in padded])

            subjPos = subjPosRaw + 1
            verbPos = verbPosRaw + 1
            subjectPosition.append(subjPos)
            verbPosition.append(verbPos)
            subjectNumber.append(NUMBER_TO_LABEL[subjNum])
            subjectTokenId.append(wordIdx[padded[subjPos]])
            lastAttractorMismatch.append(cube["last_attractor_mismatch"][slot] is True)
            verbCorrectId.append(wordIdx[nonceRec["verb_correct"]])
            verbIncorrectId.append(wordIdx[nonceRec["verb_incorrect"]])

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


# nonce versions of probe train, val and test, built once per process. Probe train is also the LM's
# validation set (valGPT_trainProbe), so its nonce version doubles as the LM's nonce agreement set
@cache
def loadNonceData():
    datasets = loadData()
    nonce = {split: buildNonceData(loadCube(split), NONCE_SEEDS[split]) for split in PROBE_SPLITS}
    # make_nonce preserves all structural fields, so these should match row-for-row.
    for split in PROBE_SPLITS:
        for key in ("subjectNumber", "subjectPosition", "verbPosition", "lastAttractorMismatch"):
            assert np.array_equal(nonce[split][key], datasets[split][key])
    return nonce


def mismatchMask(split):
    mask = loadData()[split]["lastAttractorMismatch"]
    assert mask.sum() > 0 and (~mask).sum() > 0
    return mask


def printSplitSizes():
    for split in ("VAL", "TEST"):
        mask = mismatchMask(split)
        print(f"{split.lower()} split sizes: mismatch={int(mask.sum())}  rest={int((~mask).sum())}")


# Probe data on all rows (L2 is chosen on all of probe val), with probe test also split into
# last-attractor-mismatch vs rest under PROBE_TEST_X_MISMATCH / _REST
def makeProbeData(states):
    datasets = loadData()
    data = standardizedProbeData(states, {split: datasets[split]["subjectNumber"] for split in PROBE_SPLITS})
    mask = mismatchMask("TEST")
    for group, rows in (("MISMATCH", mask), ("REST", ~mask)):
        data[f"PROBE_TEST_X_{group}"] = data["PROBE_TEST_X"][rows]
        data[f"PROBE_TEST_Y_{group}"] = data["PROBE_TEST_Y"][rows]
    return data


# Parallel to makeProbeData for the nonce sentences: trains on nonce train, chooses L2 on nonce val, reports nonce
# test; standardization uses nonce-train statistics
def makeNonceProbeData(nonceStates):
    nonce = loadNonceData()
    return standardizedProbeData(nonceStates, {split: nonce[split]["subjectNumber"] for split in PROBE_SPLITS})


# Single pass of the GPT over `data` at position verb_position - 1.
# Returns (accuracy, meanMargin) for the correct-vs-incorrect verb pair.
def lmAgreement(model, data, batchSize=100):
    tokens = data["tokens"]
    verbPosition = data["verbPosition"]
    verbCorrectId = data["verbCorrectId"]
    verbIncorrectId = data["verbIncorrectId"]
    n = len(tokens)

    allMargins = np.empty(n, dtype=np.float32)
    allCorrect = np.empty(n, dtype=bool)
    for start in range(0, n, batchSize):
        end = start + batchSize
        batch = tokens[start:end]
        logits = model.forward(batch)
        rows = np.arange(len(batch))
        preVerb = verbPosition[start:end] - 1
        logitsAtPreVerb = logits[rows, preVerb]
        c = verbCorrectId[start:end]
        w = verbIncorrectId[start:end]
        margin = logitsAtPreVerb[rows, c] - logitsAtPreVerb[rows, w]
        allMargins[start:end] = margin
        allCorrect[start:end] = margin > 0

    return float(allCorrect.mean()), float(allMargins.mean())
