Problem: attack your trained model to fool it!

Data: MNIST (https://huggingface.co/datasets/ylecun/mnist, https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

Note: train on the train part, test on the test part, considering the following metrics - recognition rate before attacks and attack success rate (ASR)

Algorithms to play with:

- Fast Gradient Sign Method (FGSM) 
- Iterative FGSM (I-FGSM) / Projected Gradient Descent (PGD)
- Momentum I-FGSM