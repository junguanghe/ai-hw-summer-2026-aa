"""MNIST adversarial-attack demo.

This script uses the same small CNN architecture as the NN homework, so its
saved `cnn_mnist_best.pth` checkpoint can be reused.  The attack strengths are
given in ordinary pixel units (0 to 1), even though the model inputs are
normalized internally.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Keep these values near the top: they are the first settings students may try.
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.001
EPSILON = 0.30       # maximum pixel change; 0.30 is a visible MNIST attack
STEP_SIZE = 0.03     # change made at each iterative step
ATTACK_STEPS = 10
PLOT_EXAMPLES = 5
MEAN = 0.1307
STD = 0.3081


class ConvNet(nn.Module):
    """The CNN used in the NN homework."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Keep these names compatible with nn/cnn_mnist.py checkpoints.
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, images):
        images = self.conv2(self.conv1(images))
        images = images.view(images.size(0), -1)
        images = self.dropout(self.relu(self.fc1(images)))
        return self.fc2(images)


def pixel_bounds(device):
    """Return the legal normalized values corresponding to black and white."""
    lower = torch.tensor((0.0 - MEAN) / STD, device=device)
    upper = torch.tensor((1.0 - MEAN) / STD, device=device)
    return lower, upper


def clip_to_image_range(images, device):
    lower, upper = pixel_bounds(device)
    return torch.clamp(images, min=lower.item(), max=upper.item())


def image_gradient(model, images, labels, loss_function):
    """Compute d(loss) / d(input image) without changing model weights."""
    images = images.detach().clone().requires_grad_(True)
    loss = loss_function(model(images), labels)
    model.zero_grad()
    loss.backward()
    return images.grad.detach()


def fgsm(model, images, labels, epsilon, loss_function, device):
    """One signed gradient step (Fast Gradient Sign Method)."""
    gradient = image_gradient(model, images, labels, loss_function)
    return clip_to_image_range(images + (epsilon / STD) * gradient.sign(), device)


def ifgsm(model, images, labels, epsilon, step_size, steps, loss_function, device):
    """Repeated FGSM, projected back into the epsilon-sized box (PGD)."""
    original = images.detach()
    adversarial = original.clone()
    epsilon_normalized = epsilon / STD

    for _ in range(steps):
        gradient = image_gradient(model, adversarial, labels, loss_function)
        adversarial = adversarial + (step_size / STD) * gradient.sign()
        difference = torch.clamp(adversarial - original, -epsilon_normalized, epsilon_normalized)
        adversarial = clip_to_image_range(original + difference, device).detach()
    return adversarial


def momentum_ifgsm(model, images, labels, epsilon, step_size, steps, loss_function, device):
    """I-FGSM with a running average of normalized input gradients."""
    original = images.detach()
    adversarial = original.clone()
    momentum = torch.zeros_like(images)
    epsilon_normalized = epsilon / STD

    for _ in range(steps):
        gradient = image_gradient(model, adversarial, labels, loss_function)
        gradient = gradient / (gradient.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        momentum = momentum + gradient
        adversarial = adversarial + (step_size / STD) * momentum.sign()
        difference = torch.clamp(adversarial - original, -epsilon_normalized, epsilon_normalized)
        adversarial = clip_to_image_range(original + difference, device).detach()
    return adversarial


def train_model(model, loader, device):
    """Small training loop, used only if no previous NN checkpoint is supplied."""
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_function = nn.CrossEntropyLoss()
    model.train()

    for epoch in range(1, EPOCHS + 1):
        correct = 0
        total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
        print(f"Epoch {epoch}/{EPOCHS}: train accuracy = {100 * correct / total:.2f}%")


def evaluate_attack(model, loader, attack, device):
    """Return clean accuracy and ASR (successes among initially correct images)."""
    loss_function = nn.CrossEntropyLoss()
    total = 0
    clean_correct = 0
    attack_successes = 0

    model.eval()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_predictions = model(images).argmax(dim=1)
        initially_correct = clean_predictions.eq(labels)

        adversarial = attack(model, images, labels, loss_function, device)
        with torch.no_grad():
            adversarial_predictions = model(adversarial).argmax(dim=1)

        total += labels.size(0)
        clean_correct += initially_correct.sum().item()
        attack_successes += (initially_correct & adversarial_predictions.ne(labels)).sum().item()

    return {
        "clean_accuracy_percent": round(100 * clean_correct / total, 2),
        "attack_success_rate_percent": round(100 * attack_successes / max(clean_correct, 1), 2),
        "initially_correct_images": clean_correct,
    }


def to_pixel_values(images):
    """Undo MNIST normalization so images can be displayed from black to white."""
    return torch.clamp(images.detach().cpu() * STD + MEAN, 0, 1)


def save_attack_examples(model, loader, attack, attack_name, epsilon, device, save_path):
    """Save original image, added change, and adversarial image for a few successes."""
    loss_function = nn.CrossEntropyLoss()
    examples = []
    model.eval()

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_predictions = model(images).argmax(dim=1)
        adversarial = attack(model, images, labels, loss_function, device)
        with torch.no_grad():
            adversarial_predictions = model(adversarial).argmax(dim=1)

        successful = clean_predictions.eq(labels) & adversarial_predictions.ne(labels)
        for index in successful.nonzero(as_tuple=True)[0].tolist():
            examples.append((
                images[index], adversarial[index], labels[index].item(),
                adversarial_predictions[index].item(),
            ))
            if len(examples) == PLOT_EXAMPLES:
                break
        if len(examples) == PLOT_EXAMPLES:
            break

    if not examples:
        print(f"No successful {attack_name} examples found, so no example plot was saved.")
        return

    figure, axes = plt.subplots(3, len(examples), figsize=(2 * len(examples), 6))
    if len(examples) == 1:
        axes = axes.reshape(3, 1)

    for column, (original, adversarial, label, adversarial_prediction) in enumerate(examples):
        original_pixels = to_pixel_values(original).squeeze()
        adversarial_pixels = to_pixel_values(adversarial).squeeze()
        # Convert this difference back into normal 0-to-1 pixel units for display.
        change = (adversarial_pixels - original_pixels).squeeze()

        axes[0, column].imshow(original_pixels, cmap="gray", vmin=0, vmax=1)
        axes[0, column].set_title(f"original\n{label} → {label}")
        axes[1, column].imshow(change, cmap="seismic", vmin=-epsilon, vmax=epsilon)
        axes[1, column].set_title("pixel change")
        axes[2, column].imshow(adversarial_pixels, cmap="gray", vmin=0, vmax=1)
        axes[2, column].set_title(f"attacked\n{label} → {adversarial_prediction}")

        for row in range(3):
            axes[row, column].axis("off")

    figure.suptitle(f"{attack_name}: successful adversarial examples (epsilon = {epsilon})")
    figure.tight_layout()
    figure.savefig(save_path, dpi=150)
    plt.close(figure)
    print(f"Saved examples to {save_path}")


def save_asr_chart(results, save_path):
    """Save one small chart that compares the attack success rates."""
    names = list(results["attacks"])
    rates = [results["attacks"][name]["attack_success_rate_percent"] for name in names]

    figure, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(names, rates, color=["#4c78a8", "#f58518", "#54a24b"])
    axis.set_ylim(0, 100)
    axis.set_ylabel("Attack success rate (%)")
    axis.set_title("How often each attack fooled initially correct predictions")
    for bar, rate in zip(bars, rates):
        axis.text(bar.get_x() + bar.get_width() / 2, rate + 2, f"{rate:.1f}%", ha="center")
    figure.tight_layout()
    figure.savefig(save_path, dpi=150)
    plt.close(figure)
    print(f"Saved ASR comparison to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Attack a MNIST CNN with three gradient attacks.")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="Checkpoint from cnn_mnist.py. If omitted, train a new small CNN.")
    parser.add_argument("--epsilon", type=float, default=EPSILON)
    parser.add_argument("--steps", type=int, default=ATTACK_STEPS)
    args = parser.parse_args()

    if not 0 <= args.epsilon <= 1:
        parser.error("--epsilon must be between 0 and 1 (pixel scale).")
    if args.steps < 1:
        parser.error("--steps must be at least 1.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    train_data = datasets.MNIST("data", train=True, download=True, transform=transform)
    test_data = datasets.MNIST("data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    model = ConvNet().to(device)
    if args.model_path:
        model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
        print(f"Loaded model: {args.model_path}")
    else:
        print("No checkpoint supplied; training a small CNN first.")
        train_model(model, train_loader, device)

    attacks = {
        "fgsm": lambda m, x, y, loss, d: fgsm(m, x, y, args.epsilon, loss, d),
        "ifgsm_pgd": lambda m, x, y, loss, d: ifgsm(m, x, y, args.epsilon, STEP_SIZE, args.steps, loss, d),
        "momentum_ifgsm": lambda m, x, y, loss, d: momentum_ifgsm(m, x, y, args.epsilon, STEP_SIZE, args.steps, loss, d),
    }

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    results = {"epsilon": args.epsilon, "steps": args.steps, "attacks": {}}
    for name, attack in attacks.items():
        metrics = evaluate_attack(model, test_loader, attack, device)
        results["attacks"][name] = metrics
        print(f"{name:16s} clean accuracy: {metrics['clean_accuracy_percent']:5.2f}% | "
              f"ASR: {metrics['attack_success_rate_percent']:5.2f}%")
        save_attack_examples(model, test_loader, attack, name, args.epsilon, device,
                             results_dir / f"{name}_examples.png")

    results_path = results_dir / "attack_metrics.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved metrics to {results_path}")
    save_asr_chart(results, results_dir / "attack_asr_comparison.png")


if __name__ == "__main__":
    main()
