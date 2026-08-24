Problem: attack your trained model to fool it!

Data: MNIST (https://huggingface.co/datasets/ylecun/mnist, https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

Note: train on the train part, test on the test part, considering the following metrics - recognition rate before attacks and attack success rate (ASR)

Algorithms to play with:

- Fast Gradient Sign Method (FGSM) 
- Iterative FGSM (I-FGSM) / Projected Gradient Descent (PGD)
- Momentum I-FGSM


# Adversarial Attacks on MNIST

This homework attacks a trained MNIST digit classifier. The code is deliberately kept in one file: `attacks_mnist.py`.

It implements:

- Fast Gradient Sign Method (FGSM)
- Iterative FGSM / Projected Gradient Descent (I-FGSM / PGD)
- Momentum I-FGSM

For each attack, it reports:

- **Clean accuracy**: recognition rate before the attack.
- **Attack success rate (ASR)**: percentage of images that were originally classified correctly but are misclassified after the attack.

## Run it

The script can reuse the CNN checkpoint from the NN homework, because it uses the same CNN architecture and MNIST normalization:

```bash
python attacks_mnist.py --model-path ../ai-hw-summer-2026-nn/results/cnn_mnist_best.pth
```

Or, run without a checkpoint to train a small CNN first:

```bash
python attacks_mnist.py
```

MNIST downloads to `data/` on the first run. The `results/` folder receives:

- `attack_metrics.json`: clean accuracy and ASR for each attack.
- `attack_asr_comparison.png`: a simple bar chart comparing ASR.
- `*_examples.png`: original digits, the pixel changes, and the resulting fooled digits for each attack.

## Simple experiments

`epsilon` is the maximum allowed change to each original pixel, on a 0-to-1 scale. Try a smaller or larger value:

```bash
python attacks_mnist.py --model-path ../ai-hw-summer-2026-nn/results/cnn_mnist_best.pth --epsilon 0.10
```

The iterative attacks use ten steps by default. You can change that with `--steps`.
