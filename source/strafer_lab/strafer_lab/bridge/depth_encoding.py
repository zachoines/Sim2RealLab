"""The D555's Z16 depth encoding, for the sim bridge's published depth: float metres to ``16UC1`` millimetres.

The camera's driver publishes ``/d555/depth/image_rect_raw`` as Z16: unsigned 16-bit millimetres
(``D555_Z16_M_PER_UNIT``), 0 for a pixel with no return. The renderer's depth is float metres, with +inf or NaN where
nothing is hit inside its frustum.
- A finite positive depth rounds to the nearest millimetre: at most half a millimetre off, at least 1 (a hit never
  reads as no return), and at most 65535, the format's 65.535 m. The renderer's far clip, ``D555_RENDER_FAR_CLIP_M``,
  is below that.
- Anything else, non-finite or not positive, is 0.
- Depth past the policy's ``DEPTH_CLIP_FAR`` keeps its millimetres: that clamp is in the policy's own observation, and
  the stream's consumers cap on their end.

Pure numpy, so it runs without ROS or Kit.
"""

from __future__ import annotations

import numpy as np

from strafer_shared.constants import D555_Z16_M_PER_UNIT

Z16_MAX = int(np.iinfo(np.uint16).max)


def depth_to_z16(depth_m: np.ndarray) -> np.ndarray:
    """Float depth in metres, any shape, to the D555's Z16: uint16 millimetres, 0 for no return."""
    depth = np.asarray(depth_m, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        hit = np.isfinite(depth) & (depth > 0)
    z16 = np.zeros(depth.shape, dtype=np.uint16)
    z16[hit] = np.clip(np.rint(depth[hit] / D555_Z16_M_PER_UNIT), 1, Z16_MAX).astype(np.uint16)
    return z16
