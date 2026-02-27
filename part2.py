import os
import time
import json
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms, models

import matplotlib.pyplot as plt


# ----------------------------
# Config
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
# Determinism helpers
# ----------------------------
def set_no_seed_nondeterministic() -> None:
    """
    Intentionally: do NOT set seeds.
    Do NOT enforce deterministic algorithms.
    """
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def set_exact_determinism(seed: int = 123) -> None:
    """
    Fix all seeds + enforce deterministic behavior.
    On CPU, single-thread helps guarantee exact equality.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)

    # CPU: enforce single-thread to avoid nondeterministic reduction order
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
# Data loaders
# ----------------------------
def build_loaders(seed: Optional[int], batch_size: int, deterministic: bool) -> Tuple[DataLoader, DataLoader]:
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

    if deterministic:
        assert seed is not None
        split_gen = torch.Generator().manual_seed(seed)
        train_subset, val_subset_aug = random_split(full_train_aug, [train_size, val_size], generator=split_gen)
    else:
        # Uncontrolled: split changes run-to-run
        train_subset, val_subset_aug = random_split(full_train_aug, [train_size, val_size])

    # Validation without augmentation
    full_train_noaug = datasets.CIFAR10(root=DATA_ROOT, train=True, download=False, transform=eval_tf)
    val_indices = val_subset_aug.indices  # type: ignore
    val_subset = Subset(full_train_noaug, val_indices)

    # Shuffle control
    shuffle_gen = torch.Generator().manual_seed(seed) if deterministic else None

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
# Plotting
# ----------------------------
def save_plots(run_dir: str, lrs, tr_acc, va_acc, tr_loss, va_loss) -> None:
    os.makedirs(run_dir, exist_ok=True)

    # LR vs epoch
    plt.figure()
    plt.plot(range(1, len(lrs) + 1), lrs)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate vs Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "lr_vs_epoch.png"))
    plt.close()

    # Train vs Val accuracy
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

    # Train vs Val loss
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


# ----------------------------
# One full training run
# ----------------------------
def run_training(recipe: Recipe, deterministic: bool, seed: Optional[int], tag: str) -> Dict:
    device = torch.device("cpu")

    train_loader, val_loader = build_loaders(seed=seed, batch_size=recipe.batch_size, deterministic=deterministic)

    model = make_resnet18_cifar10().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=recipe.lr,
        momentum=recipe.momentum,
        weight_decay=recipe.weight_decay,
        nesterov=False
    )
    scheduler = build_scheduler(recipe.schedule, optimizer, recipe.epochs)

    lrs: List[float] = []
    train_losses: List[float] = []
    val_losses: List[float] = []
    train_accs: List[float] = []
    val_accs: List[float] = []

    best_val_acc = 0.0
    best_epoch = -1

    t0 = time.time()
    for epoch in range(1, recipe.epochs + 1):
        lr_now = float(optimizer.param_groups[0]["lr"])
        lrs.append(lr_now)

        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch

        if scheduler is not None:
            scheduler.step()

        log(f"[{tag}] Epoch {epoch:02d}/{recipe.epochs} | lr={lr_now:.6g} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}% | "
            f"val_loss={va_loss:.4f} val_acc={va_acc*100:.2f}%")

    elapsed = time.time() - t0

    run_dir = os.path.join(OUT_DIR, tag)
    save_plots(run_dir, lrs, train_accs, val_accs, train_losses, val_losses)

    return {
        "tag": tag,
        "recipe": asdict(recipe),
        "deterministic": deterministic,
        "seed": seed,
        "elapsed_sec": elapsed,
        "lrs": lrs,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accs": train_accs,
        "val_accs": val_accs,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "run_dir": run_dir,
    }


def lists_match_exact(a: List[float], b: List[float]) -> bool:
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Reset output
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("Part 2: Randomness and Reproducibility (10-epoch recipe)\n\n")

    recipe = Recipe()

    log("Chosen fixed recipe from Part 1 (10 epochs):")
    log(json.dumps(asdict(recipe), indent=2))
    log("")

    # ----------------------------
    # (a) Randomness
    # ----------------------------
    log("(a) Randomness: train twice WITHOUT controlling randomness\n")

    set_no_seed_nondeterministic()
    A1 = run_training(recipe, deterministic=False, seed=None, tag="A1_uncontrolled")

    log("")
    set_no_seed_nondeterministic()
    A2 = run_training(recipe, deterministic=False, seed=None, tag="A2_uncontrolled")

    log("\nA-run summaries:")
    log(f"A1: best_val_acc={A1['best_val_acc']*100:.2f}% @ epoch {A1['best_epoch']} | elapsed={A1['elapsed_sec']:.1f}s")
    log(f"A2: best_val_acc={A2['best_val_acc']*100:.2f}% @ epoch {A2['best_epoch']} | elapsed={A2['elapsed_sec']:.1f}s")

    # Show differences (usually)
    a_same_losses = lists_match_exact(A1["val_losses"], A2["val_losses"])
    a_same_accs = lists_match_exact(A1["val_accs"], A2["val_accs"])
    log(f"\nDo uncontrolled runs match exactly?")
    log(f"- val losses identical: {a_same_losses}")
    log(f"- val accs identical:   {a_same_accs}")
    log("Expected: False (randomness causes different curves)\n")

    log("Sources of randomness:")
    log("- Random weight initialization in ResNet-18.")
    log("- Random data augmentation (RandomCrop, RandomHorizontalFlip).")
    log("- Random shuffling of training data.")
    log("- Random train/validation split when not using a seeded generator.\n")

    # ----------------------------
    # (b) Exact reproducibility
    # ----------------------------
    log("(b) Exact Reproducibility: fix all seeds + enforce deterministic behavior\n")

    SEED = 123
    set_exact_determinism(SEED)
    B1 = run_training(recipe, deterministic=True, seed=SEED, tag="B1_deterministic")

    log("")
    set_exact_determinism(SEED)
    B2 = run_training(recipe, deterministic=True, seed=SEED, tag="B2_deterministic")

    b_losses_match = lists_match_exact(B1["val_losses"], B2["val_losses"]) and lists_match_exact(B1["train_losses"], B2["train_losses"])
    b_accs_match = lists_match_exact(B1["val_accs"], B2["val_accs"]) and lists_match_exact(B1["train_accs"], B2["train_accs"])

    log("\nB-run summaries:")
    log(f"B1: best_val_acc={B1['best_val_acc']*100:.2f}% @ epoch {B1['best_epoch']} | elapsed={B1['elapsed_sec']:.1f}s")
    log(f"B2: best_val_acc={B2['best_val_acc']*100:.2f}% @ epoch {B2['best_epoch']} | elapsed={B2['elapsed_sec']:.1f}s")

    log("\nVerification (must be EXACT):")
    log(f"- Loss values match exactly: {b_losses_match}")
    log(f"- Validation accuracy matches exactly: {b_accs_match}")

    # Hard requirement: assert exact equality
    assert b_losses_match, "Loss values did NOT match exactly under deterministic settings."
    assert b_accs_match, "Validation accuracies did NOT match exactly under deterministic settings."

    log("\nHow determinism was enforced:")
    log(f"- Fixed seeds for Python, NumPy, and PyTorch (seed={SEED}).")
    log("- Set PYTHONHASHSEED.")
    log("- Enabled torch.use_deterministic_algorithms(True).")
    log("- Forced single-thread CPU execution to stabilize reductions.")
    log("- Used fixed generators for random_split and DataLoader shuffling.")
    log("- Used num_workers=0 for DataLoader.\n")

    log("Plots saved per run under runs_part2/ (each run has LR/Acc/Loss plots).")
    print(f"Done. Wrote {OUT_TXT} and saved plots under {OUT_DIR}/")


if __name__ == "__main__":
    main()