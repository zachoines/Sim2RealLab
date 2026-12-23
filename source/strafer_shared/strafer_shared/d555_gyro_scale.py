"""The D555 gyro's scale on librealsense's Linux HID path, and the combinations it holds for.

librealsense sizes one gyro count at the D555's +/-125 deg/s range as 250/65536 deg/s. On the
HID path, librealsense 2.58.4 converts the counts of every D500 firmware at 1e-4 deg/s each, a
factor that expects the HID backend to have multiplied them by 10000 first. Its Linux backend
leaves them unscaled, so on Linux the gyro reads low by the ratio of the two. From 2.59.1,
librealsense applies 1e-4 deg/s only to firmware 7.58.40672.12546 and later.
``strafer_perception.gyro_scale_relay`` multiplies the wrapper's gyro by that ratio, but only
on a combination listed here. A librealsense or camera firmware that scales the gyro itself
would otherwise be corrected twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# librealsense 2.58.4, src/ds/d500/d500-motion.cpp lines 51 and 55: one raw gyro count at a
# dynamic range of +/-125 deg/s.
GYRO_COUNT_DEG_S = 250.0 / 65536.0

# librealsense 2.58.4, src/ds/d500/d500-motion.cpp lines 57-58: the per-count factor of the HID
# path. It assumes set_gyro_scale_factor(10000) (line 112) has scaled the counts, and the Linux
# backend's set_gyro_scale_factor is empty (src/linux/backend-hid.h line 219).
HID_GYRO_COUNT_DEG_S = 1e-4

D555_GYRO_SCALE = GYRO_COUNT_DEG_S / HID_GYRO_COUNT_DEG_S


@dataclass(frozen=True)
class GyroScaleCombination:
    """A librealsense version, camera firmware and connection, and the gyro factor they need."""

    librealsense: str
    firmware: str
    connection: str
    factor: float


# A combination whose gyro already reads at its true rate is listed with factor 1.0.
D555_GYRO_SCALE_COMBINATIONS: tuple[GyroScaleCombination, ...] = (
    GyroScaleCombination(
        librealsense="2.58.4",
        firmware="7.56.19918.835",
        connection="USB",
        factor=D555_GYRO_SCALE,
    ),
)


def gyro_scale_for(
    librealsense: str,
    firmware: str,
    connection: str,
    combinations: tuple[GyroScaleCombination, ...] = D555_GYRO_SCALE_COMBINATIONS,
) -> Optional[float]:
    """The listed factor for this combination, or None when it is not listed."""
    for combo in combinations:
        if (combo.librealsense, combo.firmware, combo.connection) == (
            librealsense,
            firmware,
            connection,
        ):
            return combo.factor
    return None
