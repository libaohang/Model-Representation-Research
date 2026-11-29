import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "transformer_model"))

from probes.make_control import PROBE_LAYERS, loadData, loadModel, extractStates, fitAndScore, printTable, checkpointArgs
from experiments.make_data import makeNonceProbeData, loadNonceData, lmAgreement
from experiments.attractor_mismatch import fitMismatch


# The singular/plural probe on nonce sentences: trained on nonce probe train, L2 chosen on nonce probe val,
# scored on nonce probe test. Takes states extracted from loadNonceData()
def fitNonce(nonceStates):
    data = makeNonceProbeData(nonceStates)
    return fitAndScore(data, {"nonce": (data["PROBE_TEST_X"], data["PROBE_TEST_Y"])})


# Agreement accuracy of the GPT on the LM validation set (valGPT_trainProbe.npz) in normal and nonce form
def lmNonceAgreement(model):
    normalAcc, normalMargin = lmAgreement(model, loadData()["TRAIN"])
    nonceAcc, nonceMargin = lmAgreement(model, loadNonceData()["TRAIN"])
    print(f"\n=== LM agreement on LM-val (valGPT_trainProbe.npz) ===")
    print(f"  normal: accuracy = {normalAcc:.4f}  mean margin = {normalMargin:.4f}")
    print(f"  nonce : accuracy = {nonceAcc:.4f}  mean margin = {nonceMargin:.4f}")
    print(f"  gap   : accuracy = {normalAcc - nonceAcc:+.4f}  mean margin = {normalMargin - nonceMargin:+.4f}")
    return normalAcc, normalMargin, nonceAcc, nonceMargin


if __name__ == "__main__":
    args = checkpointArgs("Normal vs nonce probes at every layer of one GPT checkpoint")
    model = loadModel(args.seed, args.epoch)
    results = []
    for layer in PROBE_LAYERS:
        rows = {"normal": fitMismatch(extractStates(model, layer, loadData()))["normal"]}
        rows.update(fitNonce(extractStates(model, layer, loadNonceData())))
        results.append((layer, rows))
    printTable(f"Normal vs nonce, seed {args.seed}, epoch {args.epoch}", results, ["normal", "nonce"])
    print("\nnormal - nonce test accuracy by layer: " +
          "  ".join(f"L{layer} {rows['normal']['testAcc'] - rows['nonce']['testAcc']:+.4f}" for layer, rows in results))
    lmNonceAgreement(model)
