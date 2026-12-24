# LeNet-5 on MNIST (PyTorch)

A PyTorch implementation of the LeNet-5 convolutional neural network, trained from scratch to classify handwritten digits from the MNIST dataset. The notebook covers the full workflow: data loading, model definition, training, evaluation, visualization and saving the trained weights.

## Results

| Metric | Value |
|---|---|
| Test accuracy | `88.27%` |
| Best validation accuracy | `99.24%` |
| Trainable parameters | `<weight, bias>` |

## Model architecture

| Layer | Output shape | Details |
|---|---|---|
| Input | 1 × 32 × 32 | MNIST 28×28 images padded to 32×32 |
| C1: Conv | 6 × 28 × 28 | 5×5 kernel, Tanh |
| S2: AvgPool | 6 × 14 × 14 | 2×2, stride 2 |
| C3: Conv | 16 × 10 × 10 | 5×5 kernel, Tanh |
| S4: AvgPool | 16 × 5 × 5 | 2×2, stride 2 |
| C5 | 120 | 5×5 conv (or Linear 400 → 120), Tanh |
| F6: Linear | 84 | Tanh |
| Output: Linear | 10 | Raw logits, used with `CrossEntropyLoss` |

Differences from the original 1998 paper (common in modern implementations):

- Standard `Tanh` activations instead of the paper's scaled tanh.
- Plain average pooling, without trainable coefficients.
- C3 is fully connected to all 6 input maps, instead of using the paper's sparse connection table.
- A linear output layer with cross-entropy loss, instead of RBF output units.

## Training setup

| Setting | Value |
|---|---|
| Dataset | MNIST (60,000 train / 10,000 test), with a validation set held out from the training data |
| Batch size | 128 |
| Loss | Cross-entropy |
| Optimizer | `<Adam>`, learning rate `<0.001>` |
| Epochs | `<50>` |
| Random seed | `<42>` |
| Device | `<nvidia RTX 4050>` |

## Repository contents

```
.
├── Retrain_LeNet_on_MNIST_Dataset    # main notebook
├── lenet_best.pth       # trained weights (PyTorch state_dict)
├── requirements.txt     # Python dependencies
└── README.md
```

## How to run

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/lenet-mnist-pytorch.git
   cd lenet-mnist-pytorch
   ```

2. Create and activate an environment (conda or venv), then install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   For GPU training, install the CUDA build of PyTorch first by following the instructions at [pytorch.org](https://pytorch.org/get-started/locally/).

3. Start Jupyter and open the notebook:

   ```bash
   jupyter notebook Retrain_LeNet_on_MNIST_Dataset
   ```

4. Run all cells. MNIST is downloaded automatically into a local `data/` folder, which is not tracked by Git.

## Loading the trained model

`lenet_best.pth` stores the weights only (a `state_dict`), so create the model class from the notebook first, then load the weights:

```python
model = LeNet()                      # use your model class name from the notebook
model.load_state_dict(torch.load("lenet_best.pth", map_location="cpu"))
model.eval()
```

## References

- Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE, 1998.
- Training and evaluation loop structure adapted from [Zero to Mastery: Learn PyTorch for Deep Learning, Chapter 03 (Computer Vision)](https://www.learnpytorch.io/03_pytorch_computer_vision/).

## Author

`<Taha Bin Nasir>` · [GitHub](https://github.com/Taha-Bin-Nasir)

## License

Released under the MIT License.
