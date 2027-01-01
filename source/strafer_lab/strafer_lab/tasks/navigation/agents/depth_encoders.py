"""The depth encoder of the Strafer navigation policies.

Compresses the single-channel policy depth image (80×45, DEPTH_WIDTH×DEPTH_HEIGHT) into a compact embedding: a frozen
DeFM (Depth Foundation Model) backbone and a trainable linear projection. DeFM is a ViT/CNN pretrained on 60M depth
images via DINOv2-style self-distillation (ETH Zurich, Jan 2026). Only the projection trains (24,704 parameters for
EfficientNet-B0 at 128 outputs).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from strafer_shared.constants import DEPTH_HEIGHT, DEPTH_SCALE, DEPTH_WIDTH


# ---------------------------------------------------------------------------
# DeFM Depth Encoder (frozen pretrained backbone + trainable projection)
# See https://github.com/leggedrobotics/defm
# ---------------------------------------------------------------------------

_DEFM_INPUT_SIZE = 224

# The DeFM backbone the depth policies carry, its code and weights pinned (each
# repository's main moves): the GitHub commit torch.hub loads the model code
# from, and the Hugging Face revision of the weights. A cached commit resolves
# without a network request.
_DEFM_MODEL = "efficientnet_b0"
_DEFM_CODE_REPO = "leggedrobotics/defm"
_DEFM_CODE_COMMIT = "d987df5c93b5b056b8c97b59fef18fce8d1af9cd"
_DEFM_WEIGHTS_REPO = "leggedrobotics/defm"
_DEFM_WEIGHTS_REVISION = "b6c9eb68ac833ccd93bf2571279235cb9b065251"


def _load_defm_backbone() -> tuple[nn.Module, int]:
    """Load a frozen DeFM backbone via torch.hub, with the pinned weights.

    Returns (backbone_module, feature_dim).
    """
    from huggingface_hub import hf_hub_download

    print(
        f"[DeFMDepthEncoder] Loading DeFM backbone: {_DEFM_MODEL} "
        f"(code {_DEFM_CODE_COMMIT[:8]}, weights {_DEFM_WEIGHTS_REVISION[:8]})"
    )
    weights_path = hf_hub_download(
        repo_id=_DEFM_WEIGHTS_REPO,
        filename=f"defm_{_DEFM_MODEL}.pth",
        revision=_DEFM_WEIGHTS_REVISION,
    )
    # torch.hub validates a ref only as a branch or tag tip, so a pinned commit
    # skips it; trust_repo avoids the interactive prompt on a fresh machine.
    model = torch.hub.load(
        f"{_DEFM_CODE_REPO}:{_DEFM_CODE_COMMIT}",
        f"defm_{_DEFM_MODEL}",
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

    print(f"[DeFMDepthEncoder] Loaded: {_DEFM_MODEL}, feature_dim={feature_dim}")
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

    def __init__(self, output_dim: int):
        super().__init__()
        self.backbone, backbone_dim = _load_defm_backbone()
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
        return self.with_maps(depth_flat)[0]

    def with_maps(self, depth_flat: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The embedding and, from the same pass of the backbone, its maps at 1/8, 1/16 and 1/32 of the input's size.
        They still say where in the picture a thing stood, which the embedding averages away."""
        # Obs-normalized [0, 1] -> metric meters (see class docstring).
        x = (depth_flat / DEPTH_SCALE).view(-1, 1, DEPTH_HEIGHT, DEPTH_WIDTH)
        x = self._preprocess(
            x,
            target_size=_DEFM_INPUT_SIZE,
            cnn_padding=True,
            device=depth_flat.device,
        )
        with torch.no_grad():
            out = self.backbone.forward_no_bifpn(x)
        return self.projection(out["global_backbone"]), out["dense_feats"]
