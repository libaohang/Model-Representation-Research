import time

import numpy as np
from Test import testNetwork

# sequences : (numSentences, maxLen) integer token ids, one sentence per row, right-padded with padId
# valData : held-out data evaluated at the end of every epoch; dict of aligned arrays from buildDataset in train_gpt.py
#           (tokens in the same format as sequences, plus the main verb's position and correct/incorrect forms)
# saveDir : existing folder to save the weights to after every epoch; None skips saving
# extraEval : optional function of the network returning a dict of further metrics, run after every epoch
# Returns one dict of validation metrics per epoch (epoch 1 first)
def trainNetwork(network, loss, optimizer, sequences, padId, valData, epochs = 5, batchSize = 100, lrDecayStart=10, saveDir=None,
                 extraEval=None):
    sampleSize = sequences.shape[0]
    history = []
    
    for epoch in range(epochs):
        t0 = time.time()
        epochLoss = 0.0
        numBatches = 0

        indices = np.random.permutation(sampleSize)
        sequences = sequences[indices]

        for batch in range(0, sampleSize, batchSize):
            batchSeq = sequences[batch : batch + batchSize]
            # Next-token prediction: the target at each position is the following token
            batchX = batchSeq[:, :-1]
            batchY = batchSeq[:, 1:]

            # Skip zeroing for the first batch since gradients have not been initialized
            if(epoch > 0 or batch > 0):
                network.zeroGradient()
            # logits : (batch, maxLen - 1, vocabSize)
            logits = network.forward(batchX)

            # Positions whose target is padding are excluded from the loss and get zero gradient
            batchLoss, gradient = loss(logits, batchY, ignoreIndex=padId)
            epochLoss += batchLoss
            numBatches += 1

            network.backward(gradient)
            optimizer.step()

        if (epoch == lrDecayStart - 1):
            print("lr decay")
            optimizer.lrDecay()
        epochLoss /= numBatches

        print(f"Training error on epoch {1 + epoch} is {epochLoss}")
        print(f"Epoch {1 + epoch} took {time.time() - t0:.0f}s")

        valLoss, agreementAcc, lastMismatchAcc, margin, lastMismatchMargin = testNetwork(network, valData, loss, padId, batchSize)
        print(f"Validation error on epoch {1 + epoch} is {valLoss}")
        print(f"Validation agreement accuracy on epoch {1 + epoch} is {agreementAcc}")
        print(f"Validation agreement accuracy (last attractor mismatched) on epoch {1 + epoch} is {lastMismatchAcc}")
        print(f"Validation margin on epoch {1 + epoch} is {margin}")
        print(f"Validation margin (last attractor mismatched) on epoch {1 + epoch} is {lastMismatchMargin}")

        if saveDir is not None:
            params = [arr for (arr, name) in network.parameters()]
            np.savez(f"{saveDir}/GPT_{1 + epoch}epochs.npz", *params)

        metrics = {"epoch": 1 + epoch, "trainLoss": float(epochLoss), "valLoss": valLoss, "agreementAcc": agreementAcc,
                   "mismatchAgreementAcc": lastMismatchAcc, "margin": margin, "mismatchMargin": lastMismatchMargin}
        if extraEval is not None:
            metrics.update(extraEval(network))
        history.append(metrics)

    return network, history
