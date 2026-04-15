import argparse
import csv
from pathlib import Path
import sys

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

if __package__ is None or __package__ == "":
    # Allow running as: python benchmark/train_benchmark.py
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from benchmark.dataset import build_stacked_loaders
    from benchmark.models import build_model
    from config import get_config
    from utils.functions import setup_seed
else:
    # Allow running as module: python -m benchmark.train_benchmark
    from .dataset import build_stacked_loaders
    from .models import build_model
    from config import get_config
    from utils.functions import setup_seed


def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    y_true, y_pred = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(loader, leave=False):
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item()
            y_true.append(y.cpu())
            y_pred.append(torch.argmax(logits, dim=1).cpu())
    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    return {
        "loss": total_loss / max(1, len(loader)),
        "acc": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }


def train_one(model_name, args, cfg):
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    loaders = build_stacked_loaders(
        cfg,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        img_size=args.img_size,
        normalize=not args.no_norm,
    )

    model = build_model(
        model_name,
        num_classes=cfg["num_classes"],
        pretrained=args.pretrained,
        in_channels=4,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    ckpt_dir = Path(args.save_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{model_name}_best.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in tqdm(loaders["train"], desc=f"{model_name} epoch {epoch}/{args.epochs}", leave=False):
            x = batch["image"].to(device)
            y = batch["label"].to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()

        valid_metrics = evaluate(model, loaders["valid"], device)
        if valid_metrics["f1_macro"] > best_f1:
            best_f1 = valid_metrics["f1_macro"]
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"[{model_name}] epoch={epoch} train_loss={running / max(1, len(loaders['train'])):.4f} "
            f"valid_acc={valid_metrics['acc']:.4f} valid_f1={valid_metrics['f1_macro']:.4f}"
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_metrics = evaluate(model, loaders["test"], device)
    print(f"[{model_name}] TEST acc={test_metrics['acc']:.4f} f1={test_metrics['f1_macro']:.4f}")
    return {
        "model": model_name,
        "acc": round(test_metrics["acc"], 4),
        "f1_macro": round(test_metrics["f1_macro"], 4),
        "best_ckpt": str(ckpt_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["resnet18", "densenet121", "efficientnet_b0", "vit_b_16"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--no-norm", action="store_true")
    parser.add_argument("--save-dir", default="benchmark/checkpoints")
    parser.add_argument("--out-csv", default="benchmark/results.csv")
    parser.add_argument("--config", default="config/config.json")
    args = parser.parse_args()

    setup_seed(args.seed)
    cfg = get_config("emoe", "emo_data", args.config)
    cfg["seed"] = args.seed

    results = []
    for model_name in args.models:
        try:
            results.append(train_one(model_name, args, cfg))
        except Exception as e:
            print(f"[{model_name}] failed/skipped: {e}")

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "acc", "f1_macro", "best_ckpt"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    main()
