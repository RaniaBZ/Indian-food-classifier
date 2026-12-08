from __future__ import annotations

MODES = ("frozen", "lora", "finetune")
DEFAULT_MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"


def build_model(name: str, num_classes: int, mode: str = "finetune", pretrained: bool = True,
                lora_r: int = 16, lora_alpha: int = 32):
    """mode='frozen':   train only the new classifier head (the baseline).
    mode='lora':     freeze the backbone, train low-rank adapters on the attention layers + the head.
    mode='finetune': train every layer, starting from the pretrained weights."""
    import timm

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    if mode == "frozen":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    elif mode == "lora":
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.1,
            target_modules=["qkv", "proj"],  # attention in/out projections of each block (also matches patch_embed.proj)
            modules_to_save=["head"],  # the new classifier is trained in full
        )
        model = get_peft_model(model, cfg)
    return model


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
