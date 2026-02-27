import os
import time
import json
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms, models

import matplotlib.pyplot as plt


OUT_TXT = "part3.txt"
OUT_DIR = "runs_part3"
DATA_ROOT = "./data"


def log(line: str) -> None:
    with open(OUT_TXT, "a", encoding="utf-8") as f:
        f.write(line + ("\n" if not line.endswith("\n") else ""))


def set_exact_determinism(seed: int = 123) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # enforce determinism
    torch.use_deterministic_algorithms(True)

    # CPU exactness
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    # GPU flags (harmless on CPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_resnet18_cifar10(num_classes: int = 10) -> nn.Module:
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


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
    grad_div_n: int | None,
) -> Tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        if grad_div_n is not None:
            n = float(grad_div_n)
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(n)

        optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        correct += int((logits.argmax(1) == y).sum().item())
        total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def lists_exact(a: List[float], b: List[float]) -> bool:
    return len(a) == len(b) and all(x == y for x, y in zip(a, b))


def max_param_abs_diff(sd1: Dict[str, torch.Tensor], sd2: Dict[str, torch.Tensor]) -> float:
    m = 0.0
    for k in sd1.keys():
        a = sd1[k]
        b = sd2[k]
        if torch.is_floating_point(a):
            d = (a - b).abs().max().item()
            if d > m:
                m = d
    return float(m)


def save_plots(run_dir: str, n: int, base: Dict, scaled: Dict) -> None:
    os.makedirs(run_dir, exist_ok=True)

    # LR vs epoch
    plt.figure()
    plt.plot(range(1, len(base["lrs"]) + 1), base["lrs"], label="Baseline LR")
    plt.plot(range(1, len(scaled["lrs"]) + 1), scaled["lrs"], label=f"Scaled LR (n={n})")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate vs Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, f"lr_vs_epoch_n{n}.png"))
    plt.close()

    # Accuracy
    plt.figure()
    plt.plot(range(1, len(base["train_accs"]) + 1), base["train_accs"], label="Train Acc (baseline)")
    plt.plot(range(1, len(base["val_accs"]) + 1), base["val_accs"], label="Val Acc (baseline)")
    plt.plot(range(1, len(scaled["train_accs"]) + 1), scaled["train_accs"], label=f"Train Acc (scaled n={n})")
    plt.plot(range(1, len(scaled["val_accs"]) + 1), scaled["val_accs"], label=f"Val Acc (scaled n={n})")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, f"acc_train_vs_val_n{n}.png"))
    plt.close()

    # Loss
    plt.figure()
    plt.plot(range(1, len(base["train_losses"]) + 1), base["train_losses"], label="Train Loss (baseline)")
    plt.plot(range(1, len(base["val_losses"]) + 1), base["val_losses"], label="Val Loss (baseline)")
    plt.plot(range(1, len(scaled["train_losses"]) + 1), scaled["train_losses"], label=f"Train Loss (scaled n={n})")
    plt.plot(range(1, len(scaled["val_losses"]) + 1), scaled["val_losses"], label=f"Val Loss (scaled n={n})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, f"loss_train_vs_val_n{n}.png"))
    plt.close()


@dataclass
class Recipe:
    # use same “shape” as Part 2, but vanilla SGD assumptions:
    lr: float = 0.1
    schedule: str = "cosine"
    batch_size: int = 128
    epochs: int = 10
    momentum: float = 0.0
    weight_decay: float = 0.0
    seed: int = 123


def run_baseline_and_scaled(recipe: Recipe, n: int) -> Dict:
    device = torch.device("cpu")
    criterion = nn.CrossEntropyLoss()

    # ---------- baseline ----------
    set_exact_determinism(recipe.seed)
    train_loader, val_loader = build_loaders(recipe.seed, recipe.batch_size)

    model_base = make_resnet18_cifar10().to(device)
    opt_base = optim.SGD(model_base.parameters(), lr=recipe.lr, momentum=recipe.momentum, weight_decay=recipe.weight_decay)
    sch_base = optim.lr_scheduler.CosineAnnealingLR(opt_base, T_max=recipe.epochs) if recipe.schedule == "cosine" else None

    base = {"lrs": [], "train_losses": [], "val_losses": [], "train_accs": [], "val_accs": []}

    for _ in range(recipe.epochs):
        base["lrs"].append(float(opt_base.param_groups[0]["lr"]))
        tr_loss, tr_acc = train_one_epoch(model_base, train_loader, opt_base, criterion, device, grad_div_n=None)
        va_loss, va_acc = evaluate(model_base, val_loader, criterion, device)
        base["train_losses"].append(tr_loss); base["train_accs"].append(tr_acc)
        base["val_losses"].append(va_loss);   base["val_accs"].append(va_acc)
        if sch_base is not None:
            sch_base.step()

    sd_base = {k: v.detach().cpu().clone() for k, v in model_base.state_dict().items()}

    # ---------- scaled ----------
    set_exact_determinism(recipe.seed)
    train_loader2, val_loader2 = build_loaders(recipe.seed, recipe.batch_size)

    model_scaled = make_resnet18_cifar10().to(device)
    opt_scaled = optim.SGD(model_scaled.parameters(), lr=recipe.lr * n, momentum=recipe.momentum, weight_decay=recipe.weight_decay)
    sch_scaled = optim.lr_scheduler.CosineAnnealingLR(opt_scaled, T_max=recipe.epochs) if recipe.schedule == "cosine" else None

    scaled = {"lrs": [], "train_losses": [], "val_losses": [], "train_accs": [], "val_accs": []}

    for _ in range(recipe.epochs):
        scaled["lrs"].append(float(opt_scaled.param_groups[0]["lr"]))
        tr_loss, tr_acc = train_one_epoch(model_scaled, train_loader2, opt_scaled, criterion, device, grad_div_n=n)
        va_loss, va_acc = evaluate(model_scaled, val_loader2, criterion, device)
        scaled["train_losses"].append(tr_loss); scaled["train_accs"].append(tr_acc)
        scaled["val_losses"].append(va_loss);   scaled["val_accs"].append(va_acc)
        if sch_scaled is not None:
            sch_scaled.step()

    sd_scaled = {k: v.detach().cpu().clone() for k, v in model_scaled.state_dict().items()}

    exact_losses = lists_exact(base["train_losses"], scaled["train_losses"]) and lists_exact(base["val_losses"], scaled["val_losses"])
    exact_accs = lists_exact(base["train_accs"], scaled["train_accs"]) and lists_exact(base["val_accs"], scaled["val_accs"])
    diff = max_param_abs_diff(sd_base, sd_scaled)

    return {
        "n": n,
        "recipe": asdict(recipe),
        "baseline": base,
        "scaled": scaled,
        "exact_match": {"losses": exact_losses, "accs": exact_accs},
        "max_param_abs_diff": diff,
        "best_val_acc_baseline": max(base["val_accs"]),
        "best_val_acc_scaled": max(scaled["val_accs"]),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("Part 3: Gradient Scaling (n = 2, 4)\n")
        f.write("Deterministic setup from Part 2.\n")
        f.write("Vanilla SGD only: momentum=0, weight_decay=0.\n\n")

    recipe = Recipe()
    log("Recipe (baseline η):")
    log(json.dumps(asdict(recipe), indent=2))
    log("")

    for n in [2, 4]:
        log(f"==================== n = {n} ====================")
        t0 = time.time()
        res = run_baseline_and_scaled(recipe, n)
        elapsed = time.time() - t0

        run_dir = os.path.join(OUT_DIR, f"compare_n{n}")
        save_plots(run_dir, n, res["baseline"], res["scaled"])

        log(f"Elapsed: {elapsed:.1f}s")
        log(f"Baseline best val acc: {res['best_val_acc_baseline']*100:.2f}%")
        log(f"Scaled   best val acc: {res['best_val_acc_scaled']*100:.2f}%")
        log(f"Exact match (loss curves): {res['exact_match']['losses']}")
        log(f"Exact match (acc curves):  {res['exact_match']['accs']}")
        log(f"Max |param_base - param_scaled|: {res['max_param_abs_diff']:.10g}")
        log(f"Plots saved in: {run_dir}")
        log("")

    log("Explanation:")
    log("- Theoretically, η*g and (nη)*(g/n) produce the same update for vanilla SGD.")
    log("- We enforced determinism so any differences come from floating-point rounding/order effects.")
    log("- If results are not exactly identical, tiny differences can be due to floating-point arithmetic.")
    log("- Momentum/weight decay would break the strict equivalence unless scaled consistently inside the optimizer.")

    print(f"Done. Wrote {OUT_TXT} and saved plots under {OUT_DIR}/")


if __name__ == "__main__":
    main()