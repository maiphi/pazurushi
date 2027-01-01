"""Image file helpers."""

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from pazurushi.puzzle import PuzzleError

# The limit of Pillow is against pictures from strangers; an A3 scan at 1200 dpi is above it.
Image.MAX_IMAGE_PIXELS = None

# Text field in PNG files that tells results of a command from pictures of the user.
MADE_BY = "pazurushi"


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int
    mode: str
    dpi: tuple[float, float] | None


def image_info(path: Path) -> ImageInfo:
    """Read size, mode and embedded resolution without decoding the pixel data."""
    try:
        with Image.open(path) as img:
            dpi = img.info.get("dpi")
            return ImageInfo(
                width=img.width,
                height=img.height,
                mode=img.mode,
                dpi=(float(dpi[0]), float(dpi[1])) if dpi else None,
            )
    except OSError:
        raise PuzzleError(f"cannot read image {path}") from None


def write(path: Path, img, made_by: str | None = None) -> None:
    """Write an image, or raise ``PuzzleError``. The file appears only when it is complete; a
    symlink is replaced, not followed. ``made_by`` marks a PNG as the result of that command."""
    # Imported here so that light commands do not pay for loading OpenCV and NumPy.
    import cv2

    from pazurushi import store

    # Encoded in memory, because ``cv2.imwrite`` does not notice a full disk with small images.
    if made_by is None:
        encoded, buffer = cv2.imencode(path.suffix, img)
        if not encoded:
            raise PuzzleError(f"cannot write image {path}")
        data = buffer.data
    else:
        info = PngInfo()
        info.add_text(MADE_BY, made_by)
        order = cv2.COLOR_BGRA2RGBA if img.shape[2] == 4 else cv2.COLOR_BGR2RGB
        file = io.BytesIO()
        rgb = Image.fromarray(cv2.cvtColor(img, order))
        rgb.save(file, format="PNG", pnginfo=info, compress_level=1)
        data = file.getbuffer()
    try:
        store.replace_file(path, lambda f: f.write(data))
    except OSError as e:
        raise PuzzleError(f"cannot write image {path}: {e}") from None


def made_by(path: Path) -> str | None:
    """The command that wrote the image (see ``write``); None for any other file."""
    try:
        with Image.open(path) as img:
            return img.info.get(MADE_BY)
    except OSError:
        return None
