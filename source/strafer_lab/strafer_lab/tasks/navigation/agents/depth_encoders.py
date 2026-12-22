"""Depth encoder modules for Strafer navigation.

Provides two encoder options for compressing the single-channel policy depth
image (80×45, DEPTH_WIDTH×DEPTH_HEIGHT) into compact embeddings:

    "defm" (default, recommended):
        Frozen DeFM (Depth Foundation Model) backbone + trainable linear
        projection.  DeFM is a ViT/CNN pretrained on 60M depth images via
        DINOv2-style self-distillation (ETH Zurich, Jan 2026).  Only the
        projection head trains (24,704 parameters for EfficientNet-B0 at 128
        outputs).

    "cnn":
        Custom BN+residual CNN with SpatialSoftArgmax, trained from scratch.
        ~80K params.  Useful when DeFM is unavailable or for fast iteration;
        a run gets it only by asking for it.

A request for DeFM builds DeFM or raises: the factory never substitutes the CNN.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from strafer_shared.constants import DEPTH_HEIGHT, DEPTH_SCALE, DEPTH_WIDTH


def _conv_stack_feature_hw(height: int, width: int) -> tuple[int, int]:
    """Feature-map (H, W) after ``DepthEncoder``'s 4-conv stack.

    Kept in lock-step with the convs in :class:`DepthEncoder` (conv1/2/4 are
    stride-2, conv3 is stride-1) so the SpatialSoftArgmax grid is derived from
    the input resolution rather than hard-coded (80×45 → 6×10).
    """

    def out(n: int, k: int, s: int, p: int) -> int:
        return (n + 2 * p - k) // s + 1

    for k, s, p in ((5, 2, 2), (3, 2, 1), (3, 1, 1), (3, 2, 1)):
        height = out(height, k, s, p)
        width = out(width, k, s, p)
    return height, width


# ---------------------------------------------------------------------------
# Spatial Soft-Argmax (used by CNN encoder)
# ---------------------------------------------------------------------------


class SpatialSoftArgmax(nn.Module):
    """Differentiable spatial soft-argmax over 2D feature maps.

    For each channel, computes a softmax over all spatial positions and returns
    the expected (x, y) coordinates.  This gives the network an explicit spatial
    prior: each filter can "point at" a location in the image.

    Input:  (B, C, H, W)
    Output: (B, C*2) — (x, y) per channel, normalized to [-1, 1].
    """

    def __init__(self, temperature: float = 1.0, height: int = 8, width: int = 10):
        super().__init__()
        self.temperature = temperature
        grid_y = torch.linspace(-1, 1, height).view(1, 1, height, 1)
        grid_x = torch.linspace(-1, 1, width).view(1, 1, 1, width)
        self.register_buffer("_grid_y", grid_y)
        self.register_buffer("_grid_x", grid_x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        flat = x.view(B, C, -1)
        weights = torch.softmax(flat / self.temperature, dim=-1)
        weights = weights.view(B, C, H, W)
        exp_x = (weights * self._grid_x).sum(dim=(2, 3))
        exp_y = (weights * self._grid_y).sum(dim=(2, 3))
        return torch.cat([exp_x, exp_y], dim=-1)


# ---------------------------------------------------------------------------
# DeFM Depth Encoder (frozen pretrained backbone + trainable projection)
# See https://github.com/leggedrobotics/defm
# ---------------------------------------------------------------------------

_DEFM_INPUT_SIZE = 224

# The DeFM code and weights the depth policies carry, both pinned (each
# repository's main moves): the GitHub commit torch.hub loads the model code
# from, and the Hugging Face revision of the weights. A cached commit resolves
# without a network request.
_DEFM_CODE_REPO = "leggedrobotics/defm"
_DEFM_CODE_COMMIT = "d987df5c93b5b056b8c97b59fef18fce8d1af9cd"
_DEFM_WEIGHTS_REPO = "leggedrobotics/defm"
_DEFM_WEIGHTS_REVISION = "b6c9eb68ac833ccd93bf2571279235cb9b065251"


def _load_defm_backbone(model_name: str) -> tuple[nn.Module, int]:
    """Load a frozen DeFM backbone via torch.hub, with the pinned weights.

    Returns (backbone_module, feature_dim).
    """
    from huggingface_hub import hf_hub_download

    print(
        f"[DeFMDepthEncoder] Loading DeFM backbone: {model_name} "
        f"(code {_DEFM_CODE_COMMIT[:8]}, weights {_DEFM_WEIGHTS_REVISION[:8]})"
    )
    weights_path = hf_hub_download(
        repo_id=_DEFM_WEIGHTS_REPO,
        filename=f"defm_{model_name}.pth",
        revision=_DEFM_WEIGHTS_REVISION,
    )
    # torch.hub validates a ref only as a branch or tag tip, so a pinned commit
    # skips it; trust_repo avoids the interactive prompt on a fresh machine.
    model = torch.hub.load(
        f"{_DEFM_CODE_REPO}:{_DEFM_CODE_COMMIT}",
        f"defm_{model_name}",
        pretrained=True,
        pretrained_path=weights_path,
        skip_validation=True,
        trust_repo=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    with torch.no_grad():
        dummy = torch.zeros(1, 3, _DEFM_INPUT_SIZE, _DEFM_INPUT_SIZE)
        out = model(dummy)
        global_feat = out["global_backbone"]
        feature_dim = global_feat.shape[-1]

    print(f"[DeFMDepthEncoder] Loaded: {model_name}, feature_dim={feature_dim}")
    return model, feature_dim


def _get_defm_preprocess():
    """Import DeFM's vectorized depth preprocessing from the pinned commit's torch.hub cache."""
    import sys
    from pathlib import Path

    hub_dir = Path(torch.hub.get_dir()) / "_".join(_DEFM_CODE_REPO.split("/") + [_DEFM_CODE_COMMIT])
    if hub_dir.is_dir() and str(hub_dir) not in sys.path:
        sys.path.insert(0, str(hub_dir))

    from defm.utils.utils import preprocess_depth_batch
    return preprocess_depth_batch


class DeFMDepthEncoder(nn.Module):
    """Frozen DeFM encoder + trainable projection head.

    Uses DeFM's native ``preprocess_depth_batch()`` to convert raw metric
    depth into the 3-channel log-normalized representation the backbone was
    pretrained on.  Only the projection layer trains (192 x 128 + 128 = 24,704
    params for EfficientNet-B0 at 128 outputs).

    The backbone is frozen in its mode too: it stays in eval whatever mode the
    encoder is put in, so its stochastic-depth blocks never drop a branch in a
    training forward pass, as in deployment. ``train`` keeps it there, and so
    does a ``copy.deepcopy``, which would otherwise rebuild torchvision's
    feature extractor in train mode.

    Input scale: the policy observation contract delivers depth normalized to
    [0, 1] (raw meters × ``DEPTH_SCALE`` applied exactly once), but DeFM's
    preprocess interprets its input as *metric meters* — its two global
    log-scale channels are anchored to absolute distance, which is the
    backbone's headline pretraining feature. ``forward`` therefore un-scales
    back to meters before handing off; feeding the normalized values directly
    would compress those channels ~1σ below the pretraining distribution and
    discard the metric information. The ONNX/TorchScript export mirrors apply
    the identical un-scale, so the exported artifact and this training encoder
    feed DeFM byte-identical input. Every observation supplier — the sim obs
    manager and the real-robot obs pipeline alike — must honor that [0, 1]
    contract (``DEPTH_SCALE`` applied once, not zero or twice), or the recovered
    "meters" are off by the mis-scale factor.
    """

    def __init__(self, output_dim: int = 128, model_name: str = "efficientnet_b0"):
        super().__init__()
        self.backbone, backbone_dim = _load_defm_backbone(model_name)
        self._preprocess = _get_defm_preprocess()
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, output_dim),
            nn.ELU(),
        )

    def train(self, mode: bool = True) -> "DeFMDepthEncoder":
        super().train(mode)
        self.backbone.eval()
        return self

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        if "backbone" in self._modules:
            self.backbone.eval()

    def forward(self, depth_flat: torch.Tensor) -> torch.Tensor:
        # Obs-normalized [0, 1] -> metric meters (see class docstring).
        x = (depth_flat / DEPTH_SCALE).view(-1, 1, DEPTH_HEIGHT, DEPTH_WIDTH)
        x = self._preprocess(
            x,
            target_size=_DEFM_INPUT_SIZE,
            cnn_padding=True,
            device=depth_flat.device,
        )
        with torch.no_grad():
            out = self.backbone(x)
            features = out["global_backbone"]
        return self.projection(features)


# ---------------------------------------------------------------------------
# Legacy CNN Depth Encoder
# ---------------------------------------------------------------------------


class DepthEncoder(nn.Module):
    """CNN encoder for the single-channel policy depth image (the legacy encoder).

    Architecture (feature-map sizes shown for the 80×45 policy input; the
    SpatialSoftArgmax grid is derived from the resolution via
    ``_conv_stack_feature_hw`` so it tracks DEPTH_HEIGHT/DEPTH_WIDTH):
        Conv(1->32, 5x5, stride=2) + BN + ELU    -> 23x40x32
        Conv(32->64, 3x3, stride=2) + BN + ELU    -> 12x20x64
        Conv(64->64, 3x3, stride=1) + BN + ELU    -> 12x20x64  (+ residual)
        Conv(64->128, 3x3, stride=2) + BN + ELU   -> 6x10x128
        SpatialSoftArgmax                          -> 256
        Linear(256 -> output_dim)                   -> output_dim
    """

    def __init__(self, output_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.act = nn.ELU()
        # Argmax grid = the conv stack's output size, derived from the policy
        # depth resolution (80×45 -> 6×10) so it tracks DEPTH_HEIGHT/DEPTH_WIDTH.
        feat_h, feat_w = _conv_stack_feature_hw(DEPTH_HEIGHT, DEPTH_WIDTH)
        self.spatial_argmax = SpatialSoftArgmax(temperature=1.0, height=feat_h, width=feat_w)
        self.fc = nn.Linear(128 * 2, output_dim)

    def forward(self, depth_flat: torch.Tensor) -> torch.Tensor:
        x = depth_flat.view(-1, 1, DEPTH_HEIGHT, DEPTH_WIDTH)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        residual = x
        x = self.act(self.bn3(self.conv3(x)))
        x = x + residual
        x = self.act(self.bn4(self.conv4(x)))
        x = self.spatial_argmax(x)
        return self.fc(x)


# ---------------------------------------------------------------------------
# Depth encoder factory
# ---------------------------------------------------------------------------


class DepthEncoderUnavailableError(RuntimeError):
    """The requested depth encoder could not be built; the exception it wraps is its ``__cause__``."""


def create_depth_encoder(
    encoder_type: str,
    output_dim: int,
    defm_model_name: str,
) -> nn.Module:
    """Create a depth encoder by type.

    ``"defm"`` builds :class:`DeFMDepthEncoder` or raises :class:`DepthEncoderUnavailableError`, naming the cause;
    it never returns the CNN in DeFM's place, so a run asked for DeFM cannot train the CNN under DeFM's name.
    ``"cnn"`` builds :class:`DepthEncoder`. Any other type raises ``ValueError``.
    """
    if encoder_type == "defm":
        try:
            return DeFMDepthEncoder(output_dim=output_dim, model_name=defm_model_name)
        except Exception as e:
            raise DepthEncoderUnavailableError(
                f"The DeFM depth encoder ({defm_model_name}) could not be built: {type(e).__name__}: {e}. "
                f"DeFM needs its pinned code ({_DEFM_CODE_REPO} at {_DEFM_CODE_COMMIT[:8]}, through torch.hub) and "
                f"weights ({_DEFM_WEIGHTS_REPO} at {_DEFM_WEIGHTS_REVISION[:8]}, from Hugging Face), cached or "
                "downloadable. To train the CNN encoder instead, ask for it: depth_encoder_type: cnn in the agent "
                "config, or --depth_encoder cnn."
            ) from e
    if encoder_type == "cnn":
        return DepthEncoder(output_dim=output_dim)
    raise ValueError(f"Unknown depth_encoder_type: {encoder_type!r}. Use 'defm' or 'cnn'.")
