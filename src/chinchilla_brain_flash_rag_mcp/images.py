"""Safe image preparation for multimodal embedding requests.

Images are decoded locally, oriented, converted to RGB, downscaled, and
re-encoded as JPEG before they are sent to an embedding provider.  The original
files are never modified.
"""

from __future__ import annotations

import base64
import io
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import Config
from .errors import ImageError

# Cohere and Azure multimodal embedding routes reject images larger than 5 MB.
MAX_IMAGE_SEND_BYTES = 5_000_000
_MIN_JPEG_QUALITY = 50
_QUALITY_STEP = 10
_MAX_SHRINK_PASSES = 12


@dataclass(frozen=True)
class PreparedImage:
    """A downscaled JPEG ready to be embedded."""

    data_url: str
    width: int
    height: int
    source_width: int
    source_height: int
    encoded_bytes: int
    quality: int


def _encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=quality,
        optimize=True,
        progressive=True,
    )
    return buffer.getvalue()


def _to_rgb(image: Image.Image) -> Image.Image:
    has_alpha = image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info)
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def prepare_image(path: Path, cfg: Config) -> PreparedImage:
    """Decode *path*, shrink it, and return a JPEG data URL.

    Raises:
        ImageError: The file is not a usable image or would exceed the
            provider's per-image size limit even after compression.
    """

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as opened:
                opened.load()
                try:
                    oriented = ImageOps.exif_transpose(opened)
                except (OSError, ValueError):
                    oriented = opened
                source_width, source_height = oriented.size
                rgb = _to_rgb(oriented)
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise ImageError(f"cannot decode image: {exc}") from exc

    try:
        rgb.thumbnail(
            (cfg.image_max_dimension, cfg.image_max_dimension),
            Image.Resampling.LANCZOS,
        )

        working = rgb
        quality = cfg.image_jpeg_quality
        encoded = _encode_jpeg(working, quality)
        passes = 0
        while len(encoded) > MAX_IMAGE_SEND_BYTES:
            passes += 1
            if passes > _MAX_SHRINK_PASSES:
                raise ImageError(
                    "cannot encode image within the 5 MB embedding limit; "
                    "lower 'image_max_dimension' or 'image_jpeg_quality'"
                )
            if quality > _MIN_JPEG_QUALITY:
                quality = max(_MIN_JPEG_QUALITY, quality - _QUALITY_STEP)
            else:
                width = max(1, int(working.width * 0.85))
                height = max(1, int(working.height * 0.85))
                if (width, height) == working.size:
                    break
                working = working.resize((width, height), Image.Resampling.LANCZOS)
            encoded = _encode_jpeg(working, quality)

        if len(encoded) > MAX_IMAGE_SEND_BYTES:
            raise ImageError(
                "cannot encode image within the 5 MB embedding limit; "
                "lower 'image_max_dimension' or 'image_jpeg_quality'"
            )
    except ImageError:
        raise
    except (OSError, ValueError) as exc:
        raise ImageError(f"cannot resize or encode image: {exc}") from exc

    data_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
    return PreparedImage(
        data_url=data_url,
        width=working.width,
        height=working.height,
        source_width=source_width,
        source_height=source_height,
        encoded_bytes=len(encoded),
        quality=quality,
    )
