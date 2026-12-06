"""Data loading. Uses the CC0 'indian-foods-dataset' from the Hugging Face Hub (15 dishes)."""
from __future__ import annotations

from .metrics import stratified_split

DATASET_ID = "bharat-raghunathan/indian-foods-dataset"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(size: int = 224):
    from torchvision import transforms as T

    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train = T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2),
            T.ToTensor(),
            norm,
        ]
    )
    # Resize then centre-crop for val/test/inference, so all three see the same preprocessing.
    evalt = T.Compose([T.Resize(int(size * 1.14)), T.CenterCrop(size), T.ToTensor(), norm])
    return train, evalt


def load_splits(val_fraction: float = 0.1, seed: int = 42, size: int = 224):
    """Return (train, val, test, class_names).

    Validation is carved out of the official train split (stratified, fixed seed).
    The official test split is only used by evaluate.py, once, at the end.
    """
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID)
    names = ds["train"].features["label"].names
    train_t, eval_t = build_transforms(size)

    def apply(tfm):
        def fn(batch):
            return {
                "pixel_values": [tfm(img.convert("RGB")) for img in batch["image"]],
                "label": batch["label"],
            }

        return fn

    tr_idx, va_idx = stratified_split(list(ds["train"]["label"]), val_fraction, seed)
    train = ds["train"].select(tr_idx)
    val = ds["train"].select(va_idx)
    test = ds["test"]
    train.set_transform(apply(train_t))
    val.set_transform(apply(eval_t))
    test.set_transform(apply(eval_t))
    return train, val, test, names
