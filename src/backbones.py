"""Additional pretrained backbones for the v2 (advanced) experiment track.

The original ``mobilenet_v2`` / ``efficientnet_b0`` builders in ``model.py``
are untouched so that the e0 checkpoint keeps loading byte-for-byte. Every
architecture registered here is wrapped in :class:`VisualProxyNet`, which
separates a pooled-feature ``backbone`` from a small ``head``. That split is
what the embedding probe, discriminative learning rates, partial fine-tuning
and the regression / hybrid targets all rely on.

torchvision backbones need only torchvision. DINOv2 and CLIP backbones are
built through ``timm`` (preinstalled on Kaggle). Inference rebuilds every model
with ``pretrained=False`` and loads the checkpoint's own weights, so no download
happens at inference time; timm must still be importable for timm backbones.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# OpenAI CLIP normalisation (differs from ImageNet; recorded in the checkpoint).
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    source: str  # "torchvision" or "timm"
    feat_dim: int
    default_image_size: int
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD
    weights: str = ""  # human-readable pretrained-weight identifier
    timm_name: Optional[str] = None
    # True when the patch-embedding grid depends on the input size (ViTs).
    size_dependent: bool = False
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


BACKBONES: Dict[str, BackboneSpec] = {
    # Same network as e0, wrapped so the new recipe can be isolated from the
    # architecture change in a controlled comparison.
    "mobilenet_v2_wrapped": BackboneSpec(
        "mobilenet_v2_wrapped", "torchvision", 1280, 224,
        weights="torchvision MobileNet_V2_Weights.IMAGENET1K_V1",
    ),
    "mobilenet_v3_large": BackboneSpec(
        "mobilenet_v3_large", "torchvision", 1280, 224,
        weights="torchvision MobileNet_V3_Large_Weights.IMAGENET1K_V2",
    ),
    "efficientnet_b2": BackboneSpec(
        "efficientnet_b2", "torchvision", 1408, 288,
        weights="torchvision EfficientNet_B2_Weights.IMAGENET1K_V1",
    ),
    "convnext_tiny": BackboneSpec(
        "convnext_tiny", "torchvision", 768, 224,
        weights="torchvision ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
    ),
    "resnet50": BackboneSpec(
        "resnet50", "torchvision", 2048, 224,
        weights="torchvision ResNet50_Weights.IMAGENET1K_V2",
    ),
    "dinov2_vits14": BackboneSpec(
        "dinov2_vits14", "timm", 384, 224,
        weights="timm vit_small_patch14_dinov2.lvd142m",
        timm_name="vit_small_patch14_dinov2.lvd142m", size_dependent=True,
    ),
    "dinov2_vitb14": BackboneSpec(
        "dinov2_vitb14", "timm", 768, 224,
        weights="timm vit_base_patch14_dinov2.lvd142m",
        timm_name="vit_base_patch14_dinov2.lvd142m", size_dependent=True,
    ),
    "clip_vitb16": BackboneSpec(
        "clip_vitb16", "timm", 768, 224, mean=CLIP_MEAN, std=CLIP_STD,
        weights="timm vit_base_patch16_clip_224.openai (image tower)",
        timm_name="vit_base_patch16_clip_224.openai", size_dependent=True,
    ),
}
NEW_ARCHITECTURES = tuple(BACKBONES)


class VisualProxyNet(nn.Module):
    """Pooled-feature backbone + dropout/linear head.

    ``stages`` lists the backbone's blocks from input to output; it drives
    partial fine-tuning and layer-wise learning-rate decay. Parameters that are
    not inside any stage (stems, embeddings, final norms) are handled by
    :func:`stage_index_of_parameters`.
    """

    def __init__(
        self,
        architecture: str,
        backbone: nn.Module,
        stages: Sequence[nn.Module],
        feat_dim: int,
        num_outputs: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.architecture = architecture
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(p=float(dropout)), nn.Linear(feat_dim, num_outputs))
        # Plain list: the modules are already registered through ``backbone``.
        self._stages: List[nn.Module] = list(stages)
        self.feat_dim = int(feat_dim)
        self.num_outputs = int(num_outputs)

    @property
    def stages(self) -> List[nn.Module]:
        return self._stages

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _tv_weights(enum_name: str, member: str, pretrained: bool):
    if not pretrained:
        return None
    return getattr(getattr(models, enum_name), member)


def _build_torchvision(name: str, pretrained: bool, progress: bool) -> Tuple[nn.Module, List[nn.Module]]:
    if name == "mobilenet_v2_wrapped":
        net = models.mobilenet_v2(weights=_tv_weights("MobileNet_V2_Weights", "IMAGENET1K_V1", pretrained), progress=progress)
        backbone = nn.Sequential(net.features, nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        return backbone, list(net.features)
    if name == "mobilenet_v3_large":
        net = models.mobilenet_v3_large(weights=_tv_weights("MobileNet_V3_Large_Weights", "IMAGENET1K_V2", pretrained), progress=progress)
        # Keep the pretrained 960 -> 1280 pre-logit layer; drop dropout + final linear.
        backbone = nn.Sequential(net.features, net.avgpool, nn.Flatten(1), net.classifier[0], net.classifier[1])
        return backbone, list(net.features)
    if name == "efficientnet_b2":
        net = models.efficientnet_b2(weights=_tv_weights("EfficientNet_B2_Weights", "IMAGENET1K_V1", pretrained), progress=progress)
        backbone = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
        return backbone, list(net.features)
    if name == "convnext_tiny":
        net = models.convnext_tiny(weights=_tv_weights("ConvNeXt_Tiny_Weights", "IMAGENET1K_V1", pretrained), progress=progress)
        # classifier = [LayerNorm2d, Flatten, Linear]; keep the pretrained norm.
        backbone = nn.Sequential(net.features, net.avgpool, net.classifier[0], nn.Flatten(1))
        return backbone, list(net.features)
    if name == "resnet50":
        net = models.resnet50(weights=_tv_weights("ResNet50_Weights", "IMAGENET1K_V2", pretrained), progress=progress)
        stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        backbone = nn.Sequential(stem, net.layer1, net.layer2, net.layer3, net.layer4,
                                 net.avgpool, nn.Flatten(1))
        return backbone, [stem, net.layer1, net.layer2, net.layer3, net.layer4]
    raise ValueError(f"Not a torchvision backbone: {name!r}")


def _build_timm(spec: BackboneSpec, pretrained: bool, image_size: int) -> Tuple[nn.Module, List[nn.Module]]:
    try:
        import timm  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            f"Backbone {spec.name!r} needs the 'timm' package (preinstalled on Kaggle). "
            "Install it with `pip install timm`."
        ) from exc
    kwargs: Dict[str, Any] = {"num_classes": 0}
    if spec.size_dependent:
        kwargs["img_size"] = int(image_size)  # timm resamples position embeddings
    net = timm.create_model(spec.timm_name, pretrained=pretrained, **kwargs)
    blocks = list(getattr(net, "blocks", []))
    if not blocks:
        raise RuntimeError(f"timm model {spec.timm_name!r} exposes no .blocks for staging.")
    return net, blocks


def create_backbone_model(
    architecture: str,
    num_outputs: int,
    *,
    pretrained: bool = True,
    progress: bool = True,
    image_size: Optional[int] = None,
    dropout: float = 0.2,
) -> VisualProxyNet:
    """Build a :class:`VisualProxyNet`. Pretrained-weight failures are fatal."""
    if architecture not in BACKBONES:
        raise ValueError(f"Unknown backbone {architecture!r}; choose from {list(BACKBONES)}.")
    spec = BACKBONES[architecture]
    size = int(image_size or spec.default_image_size)
    try:
        if spec.source == "torchvision":
            backbone, stages = _build_torchvision(architecture, pretrained, progress)
        else:
            backbone, stages = _build_timm(spec, pretrained, size)
    except RuntimeError:
        raise
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                f"Failed to load pretrained weights for {architecture!r} ({spec.weights}). "
                "Transfer learning is mandatory; enable Kaggle internet or attach the "
                "weights. Original error: " + str(exc)
            ) from exc
        raise
    return VisualProxyNet(architecture, backbone, stages, spec.feat_dim, num_outputs, dropout)


def stage_index_of_parameters(model: VisualProxyNet) -> Dict[int, int]:
    """Map ``id(parameter)`` to a depth index for layer-wise learning rates.

    Stage parameters get their stage index (0..S-1). Backbone parameters outside
    every stage come either before the stages (stem / embeddings -> -1) or after
    them (final norms / pre-logit layers -> S); they are told apart by their
    order in ``backbone.named_parameters()``. Head parameters get S + 1.
    """
    stage_of: Dict[int, int] = {}
    for index, stage in enumerate(model.stages):
        for parameter in stage.parameters():
            stage_of[id(parameter)] = index
    depth: Dict[int, int] = {}
    seen_stage = False
    n_stages = len(model.stages)
    for _, parameter in model.backbone.named_parameters():
        key = id(parameter)
        if key in stage_of:
            depth[key] = stage_of[key]
            seen_stage = True
        else:
            depth[key] = n_stages if seen_stage else -1
    for parameter in model.head.parameters():
        depth[id(parameter)] = n_stages + 1
    return depth


def set_backbone_trainable(model: VisualProxyNet, first_trainable_stage: Optional[int]) -> int:
    """Freeze the backbone up to (not including) ``first_trainable_stage``.

    ``None`` freezes the whole backbone (head-only). ``0`` (or a negative value)
    trains everything including the stem. Frozen modules are also switched to
    eval mode by :func:`apply_train_mode` so their BatchNorm statistics stay
    fixed -- the original trainer let them drift. Returns the trainable count.
    """
    depth = stage_index_of_parameters(model)
    n_stages = len(model.stages)
    for parameter in model.backbone.parameters():
        d = depth[id(parameter)]
        if first_trainable_stage is None:
            parameter.requires_grad_(False)
        elif first_trainable_stage <= 0:
            parameter.requires_grad_(True)
        else:
            parameter.requires_grad_(d >= first_trainable_stage or d == n_stages)
    for parameter in model.head.parameters():
        parameter.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def apply_train_mode(model: VisualProxyNet, training: bool) -> None:
    """``model.train(training)`` but keep fully frozen submodules in eval mode."""
    model.train(training)
    if not training:
        return
    for module in model.backbone.modules():
        params = list(module.parameters(recurse=False))
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and params and not any(p.requires_grad for p in params):
            module.eval()


def layerwise_param_groups(
    model: VisualProxyNet,
    *,
    lr_head: float,
    lr_backbone: float,
    layer_decay: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """AdamW parameter groups with discriminative / layer-wise learning rates.

    The deepest backbone depth gets ``lr_backbone``; each shallower depth is
    multiplied by ``layer_decay`` (1.0 = one shared backbone LR). The head gets
    ``lr_head``. Biases and normalisation weights get no weight decay.
    """
    depth = stage_index_of_parameters(model)
    n_stages = len(model.stages)
    groups: Dict[Tuple[int, bool], Dict[str, Any]] = {}
    for name, parameter in model.named_parameters():
        d = depth[id(parameter)]
        if d == n_stages + 1:
            lr = lr_head
        else:
            # depth n_stages (post-stage norms) shares the top stage's LR; the
            # stem (-1) sits one step below stage 0.
            steps_below_top = (n_stages - 1) - min(d, n_stages - 1)
            lr = lr_backbone * (layer_decay ** steps_below_top)
        no_decay = parameter.ndim <= 1 or name.endswith(".bias")
        key = (d, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "lr": lr, "initial_lr": lr,
                           "weight_decay": 0.0 if no_decay else weight_decay, "depth": d}
        groups[key]["params"].append(parameter)
    return [groups[key] for key in sorted(groups)]


def backbone_metadata(architecture: str, image_size: int) -> Dict[str, Any]:
    spec = BACKBONES[architecture]
    return {
        "source": spec.source,
        "weights": spec.weights,
        "timm_name": spec.timm_name,
        "feat_dim": spec.feat_dim,
        "image_size": int(image_size),
        "mean": list(spec.mean),
        "std": list(spec.std),
    }
