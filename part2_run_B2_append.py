# part2_b2_append.py
import os
import time
import json
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms, models

# IMPORTANT: avoid PyCharm interactive backend crash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------
# Config (match Part 2)
# ----------------------------
@dataclass
class Recipe:
    lr: float = 0.1
    schedule: str = "cosine"     # "none" | "step" | "cosine"
    momentum: float = 0.9
    weight_decay: float = 5e-4
    batch_size: int = 128
    epochs: int = 10


OUT_TXT = "part2.txt"
OUT_DIR = "runs_part2"
DATA_ROOT = "./data"


def log(line: str) -> None:
    with open(OUT_TXT, "a", encoding="utf-8") as f:
        f.write(line + ("\n" if not line.endswith("\n") else ""))


# ----------------------------
# Model (CIFAR-style ResNet-18)
# ----------------------------
def make_resnet18_cifar10(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ----------------------------
# Scheduler
# ----------------------------
def build_scheduler(name: str, optimizer: optim.Optimizer, epochs: int):
    name = name.lower()
    if name == "none":
        return None
    if name == "step":
        step_size = max(1, epochs // 2)
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    raise ValueError("schedule must be one of: none, step, cosine")


# ----------------------------
# Determinism (match Part 2)
# ----------------------------
def set_exact_determinism(seed: int = 123) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------
# Train / Eval
# ----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * x.size(0)
        correct += int((logits.argmax(1) == y).sum().item())
        total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        correct += int((logits.argmax(1) == y).sum().item())
        total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


# ----------------------------
# Data loaders (match Part 2 deterministic path)
# ----------------------------
def build_loaders(seed: int, batch_size: int) -> Tuple[DataLoader, DataLoader]:
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    full_train_aug = datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=train_tf)

    val_size = 5000
    train_size = len(full_train_aug) - val_size

    split_gen = torch.Generator().manual_seed(seed)
    train_subset, val_subset_aug = random_split(full_train_aug, [train_size, val_size], generator=split_gen)

    full_train_noaug = datasets.CIFAR10(root=DATA_ROOT, train=True, download=False, transform=eval_tf)
    val_indices = val_subset_aug.indices  # type: ignore
    val_subset = Subset(full_train_noaug, val_indices)

    shuffle_gen = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_gen,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    return train_loader, val_loader


# ----------------------------
# Plot saving (no show)
# ----------------------------
def save_plots(run_dir: str, lrs, tr_acc, va_acc, tr_loss, va_loss) -> None:
    os.makedirs(run_dir, exist_ok=True)

    plt.figure()
    plt.plot(range(1, len(lrs) + 1), lrs)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate vs Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "lr_vs_epoch.png"))
    plt.close()

    plt.figure()
    plt.plot(range(1, len(tr_acc) + 1), tr_acc, label="Train Acc")
    plt.plot(range(1, len(va_acc) + 1), va_acc, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "acc_train_vs_val.png"))
    plt.close()

    plt.figure()
    plt.plot(range(1, len(tr_loss) + 1), tr_loss, label="Train Loss")
    plt.plot(range(1, len(va_loss) + 1), va_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "loss_train_vs_val.png"))
    plt.close()


def main():
    if not os.path.exists(OUT_TXT):
        raise FileNotFoundError("part2.txt not found in this directory.")

    recipe = Recipe()
    SEED = 123
    TAG = "B2_deterministic"

    set_exact_determinism(SEED)
    device = torch.device("cpu")

    train_loader, val_loader = build_loaders(seed=SEED, batch_size=recipe.batch_size)

    model = make_resnet18_cifar10().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=recipe.lr,
        momentum=recipe.momentum,
        weight_decay=recipe.weight_decay,
        nesterov=False,
    )
    scheduler = build_scheduler(recipe.schedule, optimizer, recipe.epochs)

    lrs: List[float] = []
    tr_losses: List[float] = []
    va_losses: List[float] = []
    tr_accs: List[float] = []
    va_accs: List[float] = []

    best_val_acc = 0.0
    best_epoch = -1

    # Optional: add a blank line so it visually continues after your last B1 line
    if os.path.getsize(OUT_TXT) > 0:
        log("")  # ensures separation

    t0 = time.time()
    for epoch in range(1, recipe.epochs + 1):
        lr_now = float(optimizer.param_groups[0]["lr"])
        lrs.append(lr_now)

        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)

        tr_losses.append(tr_loss)
        va_losses.append(va_loss)
        tr_accs.append(tr_acc)
        va_accs.append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch

        if scheduler is not None:
            scheduler.step()

        log(f"[{TAG}] Epoch {epoch:02d}/{recipe.epochs} | lr={lr_now:.6g} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}% | "
            f"val_loss={va_loss:.4f} val_acc={va_acc*100:.2f}%")

    elapsed = time.time() - t0

    run_dir = os.path.join(OUT_DIR, TAG)
    save_plots(run_dir, lrs, tr_accs, va_accs, tr_losses, va_losses)

    log("")
    log("B2-run summary:")
    log(f"B2: best_val_acc={best_val_acc*100:.2f}% @ epoch {best_epoch} | elapsed={elapsed:.1f}s")
    log(f"Plots saved per run under {OUT_DIR}/ (B2 in {run_dir})")

    print(f"Done. Appended B2 epochs + summary to {OUT_TXT}. Plots saved in {run_dir}.")


if __name__ == "__main__":
    main()