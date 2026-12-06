"""Train one model. Example:
    python -m foodclf.train --mode lora --epochs 8 --out runs/lora
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def run_epoch(model, loader, device, optimizer=None, scaler=None, criterion=None):
    import torch

    training = optimizer is not None
    model.train(training)
    loss_sum = correct = n = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            x = batch["pixel_values"].to(device)
            y = batch["label"].to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, correct / n


def main(argv=None):
    import torch
    from torch.utils.data import DataLoader

    from .data import load_splits
    from .model import DEFAULT_MODEL, build_model, count_params

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["frozen", "lora", "finetune"], default="finetune")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 frozen, 5e-4 lora, 5e-5 finetune")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N train and N val images")
    ap.add_argument("--out", default="runs/finetune")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr or {"frozen": 1e-3, "lora": 5e-4, "finetune": 5e-5}[args.mode]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, _test, names = load_splits(seed=args.seed)
    if args.limit:
        # the dataset is stored sorted by class, so take a random sample, not the first N
        train_ds = train_ds.shuffle(seed=args.seed).select(range(args.limit))
        val_ds = val_ds.shuffle(seed=args.seed).select(range(min(args.limit, len(val_ds))))
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, **kw)
    val_dl = DataLoader(val_ds, **kw)

    model = build_model(args.model, len(names), args.mode).to(device)
    total, trainable = count_params(model)
    print(f"device={device} params={total:,} trainable={trainable:,}")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    history, best, bad = [], 0.0, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_dl, device, optimizer, scaler, criterion)
        vl, va = run_epoch(model, val_dl, device, criterion=criterion)
        sched.step()
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
        print(f"epoch {epoch}: train_acc={ta:.3f} val_acc={va:.3f} val_loss={vl:.3f}")
        if va > best:
            best, bad = va, 0
            torch.save(
                {"state_dict": model.state_dict(), "model": args.model, "classes": names, "mode": args.mode},
                out / "best.pt",
            )
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    (out / "history.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "lr": lr,
                "params_total": total,
                "params_trainable": trainable,
                "train_seconds": round(time.time() - t0, 1),
                "best_val_acc": best,
                "history": history,
            },
            indent=2,
        )
    )
    print(f"best val acc {best:.4f}; saved to {out}")


if __name__ == "__main__":
    main()
