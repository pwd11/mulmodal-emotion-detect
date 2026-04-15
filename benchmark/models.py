import importlib.util

import torch
import torch.nn as nn
from torchvision.models import (
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    ViT_B_16_Weights,
    densenet121,
    efficientnet_b0,
    resnet18,
    vit_b_16,
)


def _normalize_model_name(model_name: str) -> str:
    # Be tolerant to inputs like "(vmamba_small)" / "vmamba_small,".
    return model_name.lower().strip().strip("()[]{}").strip(",")


def _replace_conv_keep_pretrained(old_conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        in_channels,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        if old_conv.weight.shape[1] == 3 and in_channels == 4:
            new_conv.weight[:, :3] = old_conv.weight
            new_conv.weight[:, 3:4] = old_conv.weight.mean(dim=1, keepdim=True)
        else:
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


def build_model(model_name: str, num_classes: int, pretrained: bool = False, in_channels: int = 4):
    name = _normalize_model_name(model_name)

    if name == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.conv1 = _replace_conv_keep_pretrained(model.conv1, in_channels)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "densenet121":
        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        model = densenet121(weights=weights)
        model.features.conv0 = _replace_conv_keep_pretrained(model.features.conv0, in_channels)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model

    if name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        model.features[0][0] = _replace_conv_keep_pretrained(model.features[0][0], in_channels)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if name == "vit_b_16":
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        model = vit_b_16(weights=weights)
        model.conv_proj = _replace_conv_keep_pretrained(model.conv_proj, in_channels)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model

    if name in {"vmamba_tiny", "vmamba_small", "vmamba_base"}:
        if importlib.util.find_spec("timm") is None:
            raise RuntimeError("timm is not installed. Please install timm for vmamba models.")
        import timm

        # Different timm versions may register vmamba variants with longer names.
        exact_available = set(timm.list_models())
        if name in exact_available:
            chosen = name
        else:
            vmamba_names = timm.list_models("*vmamba*")
            candidates = [m for m in vmamba_names if name in m]
            if not candidates:
                preview = ", ".join(vmamba_names[:12]) if vmamba_names else "(none)"
                raise ValueError(
                    f"Requested '{model_name}' but no vmamba model matched in timm. "
                    f"Available vmamba-like names: {preview}"
                )
            # Prefer shortest candidate (usually closest alias match).
            chosen = sorted(candidates, key=len)[0]

        model = timm.create_model(chosen, pretrained=pretrained, num_classes=num_classes, in_chans=in_channels)
        return model

    raise ValueError(
        f"Unknown model '{model_name}'. Supported: "
        "resnet18, densenet121, efficientnet_b0, vit_b_16, vmamba_tiny/small/base"
    )
