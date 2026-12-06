from __future__ import annotations


def load_checkpoint(path: str, device: str = "cpu"):
    import torch

    from .model import build_model

    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["model"], len(ck["classes"]), ck["mode"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["classes"]


def predict_probs(model, images, device: str = "cpu", size: int = 224) -> list[list[float]]:
    """images: list of PIL images -> list of probability rows."""
    import torch

    from .data import build_transforms

    _, tfm = build_transforms(size)
    x = torch.stack([tfm(im.convert("RGB")) for im in images]).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1).cpu().tolist()


def top_k(probs: list[float], names: list[str], k: int = 3, threshold: float = 0.5) -> dict:
    order = sorted(range(len(probs)), key=probs.__getitem__, reverse=True)[:k]
    return {
        "confident": probs[order[0]] >= threshold,
        "top": [{"dish": names[i], "probability": probs[i]} for i in order],
    }
