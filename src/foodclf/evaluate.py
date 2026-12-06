"""Evaluate a checkpoint on the official test split (run once, at the end), or on your own photos.

    python -m foodclf.evaluate --ckpt runs/finetune/best.pt --out results/finetune_test.json
    python -m foodclf.evaluate --ckpt runs/finetune/best.pt --photos my_photos --out results/finetune_photos.json
(my_photos/<dish_name>/*.jpg, folder names must match the class names)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import metrics as m


def evaluate_probs(y_true, probs, names) -> dict:
    y_pred = [m.argmax(r) for r in probs]
    rep = m.per_class_report(y_true, y_pred, names)
    cm = m.confusion_matrix(y_true, y_pred, len(names))
    lo, hi = m.bootstrap_ci(y_true, y_pred)
    return {
        "n": len(y_true),
        "accuracy": m.accuracy(y_true, y_pred),
        "accuracy_ci95": [lo, hi],
        "top3_accuracy": m.top_k_accuracy(y_true, probs, 3),
        "macro_f1": m.macro_f1(rep),
        "ece": m.expected_calibration_error(y_true, probs),
        "selective": [m.coverage_at_threshold(y_true, probs, t) for t in (0.5, 0.7, 0.9)],
        "per_class": rep,
        "most_confused": m.most_confused_pairs(cm, names),
        "worst_misses": m.worst_misses(y_true, probs, names),
        "confusion_matrix": cm,
        "classes": names,
    }


def main(argv=None):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader

    from .predict import load_checkpoint, predict_probs

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--photos", help="folder of your own photos, one subfolder per dish")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, names = load_checkpoint(args.ckpt, device)
    y_true, probs = [], []

    if args.photos:
        for d in sorted(Path(args.photos).iterdir()):
            if d.is_dir() and d.name in names:
                for f in sorted(d.iterdir()):
                    if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                        probs += predict_probs(model, [Image.open(f)], device)
                        y_true.append(names.index(d.name))
        if not y_true:
            raise SystemExit("no photos found; folder names must match class names: " + ", ".join(names))
    else:
        from .data import load_splits

        _, _, test, _ = load_splits()
        with torch.no_grad():
            for batch in DataLoader(test, batch_size=args.batch_size):
                logits = model(batch["pixel_values"].to(device))
                probs += torch.softmax(logits, 1).cpu().tolist()
                y_true += batch["label"].tolist()

    res = evaluate_probs(y_true, probs, names)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    lo, hi = res["accuracy_ci95"]
    print(f"n={res['n']} acc={res['accuracy']:.4f} (95% CI {lo:.3f}-{hi:.3f}) "
          f"macroF1={res['macro_f1']:.4f} ECE={res['ece']:.3f}")


if __name__ == "__main__":
    main()
