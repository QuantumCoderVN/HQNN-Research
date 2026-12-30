# Hybrid Quantum-Classical Neural Networks

Experiments comparing classical networks (MLP, CNN) with hybrid models that contain a 4-qubit variational circuit (PennyLane + PyTorch) on MNIST and CIFAR-10, plus 2-qubit hybrids on the Moons dataset.

- **HQNN**: fully connected layers → quantum layer → linear classifier
- **HQCNN**: convolutional feature extractor → quantum layer → classifier
- Quantum layer: RY angle encoding, `StronglyEntanglingLayers`, Pauli-Z expectation values

## Results

Final test accuracy, read from the training curves in [`Result/`](Result) (approximate):

| Model | MNIST | CIFAR-10 |
|---|---|---|
| MLP | ~97.6 % | ~52 % |
| CNN | ~99.3 % | ~88.5 % |
| HQNN | ~90 % | ~10 % (chance level: did not learn) |
| HQCNN | ~97 % | ~55–72 % across five versions |

**These numbers are not a like-for-like comparison.** The classical configs train on the full datasets; the hybrid configs use subsets (2,000 to 5,000 training images), and HQNN on MNIST downsamples to 8×8. The results do not show a quantum advantage.

## Run

Each experiment folder is self-contained:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
cd "MNIST HQNN"
python main.py
```

The extra index is needed because `requirements.txt` pins a CUDA 12.1 build of PyTorch.

## Reproducibility note

The epoch counts in the current `config.py` files do not match the length of several curves in `Result/`, so the figures come from earlier settings.

## Structure

```
MNIST Classical/   MNIST HQNN/    MNIST HQCNN/
CIFAR10 Classical/ CIFAR10 HQNN/  CIFAR10 HQCNN/
MOON Classical/    MOON HQNN/
Result/            training curves
```

## License

MIT
