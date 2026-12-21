"""Image file helpers."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    mode: str
    dpi: tuple[float, float] | None


def image_info(path: Path) -> ImageInfo:
    """Read size, mode and embedded resolution without decoding the pixel data."""
    with Image.open(path) as img:
        dpi = img.info.get("dpi")
        return ImageInfo(
            width=img.width,
            height=img.height,
            mode=img.mode,
            dpi=(float(dpi[0]), float(dpi[1])) if dpi else None,
        )
