import os
import time
import json
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms, models

import matplotlib.pyplot as plt
from tqdm import tqdm


# ----------------------------
# Reproducibility (not “exact determinism” yet; that’s Part 2)
# ----------------------------
def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# ----------------------------
# CIFAR10 ResNet-18 (CIFAR-style stem)
# ----------------------------
def make_resnet18_cifar10(num_classes: int = 10) -> nn.Module:
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


# ----------------------------
# Train / Eval helpers
# ----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    scaler: torch.cuda.amp.GradScaler,
    show_batch_pbar: bool = False,
) -> Tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    it = loader
    if show_batch_pbar:
        it = tqdm(loader, desc="  batches", leave=False)

    for x, y in it:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


# ----------------------------
# Schedulers
# ----------------------------
def build_scheduler(name: str, optimizer: optim.Optimizer, epochs: int):
    name = name.lower()
    if name == "none":
        return None
    if name == "step":
        step_size = max(1, epochs // 2)  # faster decay for short runs
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    raise ValueError("schedule must be one of: none, step, cosine")


# ----------------------------
# Config + Logging
# ----------------------------
@dataclass
class RunConfig:
    lr: float
    schedule: str
    momentum: float
    weight_decay: float
    batch_size: int
    epochs: int
    seed: int = 42


def append_to_part1(text: str, filepath: str = "part1.txt") -> None:
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(text + ("\n" if not text.endswith("\n") else ""))


def plot_curves(run_dir: str, lrs, tr_acc, va_acc, tr_loss, va_loss) -> None:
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


def run_experiment(cfg: RunConfig, device: torch.device, out_root: str = "runs_part1") -> Dict:
    seed_all(cfg.seed)

    use_amp = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # Data transforms (keep standard aug, but short runs)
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

    # Load CIFAR10
    full_train_aug = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)

    # Train/Val split
    val_size = 5000
    train_size = len(full_train_aug) - val_size
    train_subset, val_subset_aug = random_split(
        full_train_aug, [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg.seed)
    )

    # Validation without augmentation
    full_train_noaug = datasets.CIFAR10(root="./data", train=True, download=False, transform=eval_tf)
    val_indices = val_subset_aug.indices  # type: ignore
    val_subset = Subset(full_train_noaug, val_indices)

    # Windows/CPU-safe dataloading
    num_workers = 0
    pin_memory = False

    train_loader = DataLoader(train_subset, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_subset, batch_size=256, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

    model = make_resnet18_cifar10().to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=False
    )
    scheduler = build_scheduler(cfg.schedule, optimizer, cfg.epochs)

    run_name = (
        f"lr{cfg.lr}_sch{cfg.schedule}_mom{cfg.momentum}_wd{cfg.weight_decay}"
        f"_bs{cfg.batch_size}_ep{cfg.epochs}_seed{cfg.seed}"
    )
    run_dir = os.path.join(out_root, run_name)
    os.makedirs(run_dir, exist_ok=True)

    lrs, tr_accs, va_accs, tr_losses, va_losses = [], [], [], [], []
    best_val_acc, best_epoch = 0.0, -1

    start = time.time()

    epoch_pbar = tqdm(range(1, cfg.epochs + 1),
                      desc=f"epochs (sch={cfg.schedule}, lr={cfg.lr})",
                      leave=False)

    for epoch in epoch_pbar:
        current_lr = optimizer.param_groups[0]["lr"]
        lrs.append(current_lr)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, use_amp, scaler,
            show_batch_pbar=False
        )

        # ✅ validation after every epoch
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        tr_losses.append(train_loss)
        tr_accs.append(train_acc)
        va_losses.append(val_loss)
        va_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))

        if scheduler is not None:
            scheduler.step()

        epoch_pbar.set_postfix({
            "lr": f"{current_lr:.3g}",
            "tr_acc": f"{train_acc*100:.1f}%",
            "va_acc": f"{val_acc*100:.1f}%",
            "tr_loss": f"{train_loss:.3f}",
            "va_loss": f"{val_loss:.3f}",
        })

        append_to_part1(
            f"[{run_name}] Epoch {epoch:03d}/{cfg.epochs} | "
            f"lr={current_lr:.6g} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
        )

    elapsed = time.time() - start
    plot_curves(run_dir, lrs, tr_accs, va_accs, tr_losses, va_losses)

    summary = {
        "run_name": run_name,
        "config": asdict(cfg),
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "elapsed_sec": elapsed,
        "artifacts": {
            "run_dir": run_dir,
            "lr_plot": os.path.join(run_dir, "lr_vs_epoch.png"),
            "acc_plot": os.path.join(run_dir, "acc_train_vs_val.png"),
            "loss_plot": os.path.join(run_dir, "loss_train_vs_val.png"),
        },
    }

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    append_to_part1(
        f"\nSUMMARY [{run_name}]: best_val_acc={best_val_acc*100:.2f}% at epoch {best_epoch} | "
        f"elapsed={elapsed:.1f}s\n"
    )
    return summary


def hyperparam_explanation() -> str:
    return (
        "Hyperparameter effects (brief):\n"
        "- Learning rate: biggest driver of speed/stability; too high can destabilize, too low undertrains.\n"
        "- LR schedule: decays LR; often boosts late-epoch accuracy vs constant LR.\n"
        "- Momentum: accelerates convergence; higher momentum can help but can overshoot if LR is high.\n"
        "- Weight decay: regularizes; too large hurts fit, too small can overfit.\n"
        "- Batch size: larger batches speed training on GPU and reduce gradient noise; smaller can generalize better.\n"
        "- Epochs: more epochs generally increase accuracy until overfitting; schedules/WD help.\n"
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("runs_part1", exist_ok=True)

    # Reset part1.txt
    with open("part1.txt", "w", encoding="utf-8") as f:
        f.write("Part 1: ResNet-18 on CIFAR-10 with SGD (FAST sweep + progress bars)\n")
        f.write(f"Device: {device}\n\n")

    # CPU-friendly sweep (you were on CPU in your output)
    runs = [
        RunConfig(lr=0.1,  schedule="none",   momentum=0.9,  weight_decay=5e-4, batch_size=128, epochs=10),
        RunConfig(lr=0.1,  schedule="step",   momentum=0.9,  weight_decay=5e-4, batch_size=128, epochs=10),
        RunConfig(lr=0.1,  schedule="cosine", momentum=0.9,  weight_decay=5e-4, batch_size=128, epochs=10),

        RunConfig(lr=0.05, schedule="cosine", momentum=0.9,  weight_decay=5e-4, batch_size=128, epochs=10),
        RunConfig(lr=0.1,  schedule="cosine", momentum=0.95, weight_decay=5e-4, batch_size=128, epochs=10),
        RunConfig(lr=0.1,  schedule="cosine", momentum=0.9,  weight_decay=1e-4, batch_size=64,  epochs=20),
    ]

    append_to_part1(f"Total runs planned: {len(runs)}\n")

    best_overall = {"best_val_acc": -1.0, "run_name": None, "config": None}

    for i, cfg in enumerate(tqdm(runs, desc="runs", leave=True), start=1):
        append_to_part1(f"\n=== RUN {i}/{len(runs)}: {cfg} ===")
        summary = run_experiment(cfg, device=device, out_root="runs_part1")
        if summary["best_val_acc"] > best_overall["best_val_acc"]:
            best_overall = {
                "best_val_acc": summary["best_val_acc"],
                "run_name": summary["run_name"],
                "config": summary["config"],
            }

    append_to_part1("\n====================")
    append_to_part1(f"BEST OVERALL: {best_overall['run_name']}")
    append_to_part1(f"BEST OVERALL VAL ACC: {best_overall['best_val_acc']*100:.2f}%")
    append_to_part1(f"BEST CONFIG: {json.dumps(best_overall['config'], indent=2)}")
    append_to_part1("====================\n")

    append_to_part1(hyperparam_explanation())
    print("Done. Results written to part1.txt and plots saved under runs_part1/.")


if __name__ == "__main__":
    main()