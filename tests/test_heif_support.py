import io
from typing import Any, List
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image, UnidentifiedImageError

from rembg import bg, image_formats
from rembg.commands.doctor_command import doctor_command


class _DummySession:
    """Minimal mock session that returns a centered rectangular foreground mask."""

    def predict(self, img: Image.Image, *args: Any, **kwargs: Any) -> List[Image.Image]:
        w, h = img.size
        mask = Image.new("L", (w, h), 0)
        left, top = w // 4, h // 4
        right, bottom = w - left, h - top
        mask.paste(255, (left, top, right, bottom))
        return [mask]


def _make_heif_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    img = Image.new("RGB", size, (40, 120, 200))
    bio = io.BytesIO()
    img.save(bio, format="HEIF")
    return bio.getvalue()


def test_is_heif_bytes_detection() -> None:
    fake_heic = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00"
    fake_avif = b"\x00\x00\x00\x18ftypavif\x00\x00\x00\x00"
    not_heif = b"\x89PNG\r\n\x1a\n\x00\x00\x00\r"

    assert image_formats.is_heif_bytes(fake_heic) is True
    assert image_formats.is_heif_bytes(fake_avif) is True
    assert image_formats.is_heif_bytes(not_heif) is False
    assert image_formats.is_heif_bytes(b"short") is False


def test_is_heif_extension() -> None:
    assert image_formats.is_heif_extension("photo.HEIC") is True
    assert image_formats.is_heif_extension("photo.heif") is True
    assert image_formats.is_heif_extension("photo.avif") is True
    assert image_formats.is_heif_extension("photo.png") is False
    assert image_formats.is_heif_extension("noext") is False


def test_remove_heif_bytes_returns_png() -> None:
    raw = _make_heif_bytes((64, 64))
    out = bg.remove(raw, session=_DummySession())
    assert isinstance(out, bytes)

    result = Image.open(io.BytesIO(out))
    assert result.format == "PNG"
    assert result.size == (64, 64)
    assert result.mode == "RGBA"


def test_missing_heif_gives_actionable_error() -> None:
    fake_heic = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00"
    with patch.object(bg, "register_heif_support", return_value=False):
        with pytest.raises(UnidentifiedImageError, match="pillow-heif"):
            bg.remove(fake_heic, session=_DummySession())


def test_trim_transparent_crops_with_padding() -> None:
    raw = io.BytesIO()
    Image.new("RGB", (80, 80), (255, 0, 0)).save(raw, format="PNG")
    out = bg.remove(raw.getvalue(), session=_DummySession(), trim=True, trim_padding=4)
    assert isinstance(out, bytes)

    result = Image.open(io.BytesIO(out))
    # Centered box is 40x40 (from 20..60), plus 4px padding on each side = 48x48.
    assert result.size == (48, 48)


def test_max_size_downscales_proportionally() -> None:
    raw = io.BytesIO()
    Image.new("RGB", (200, 100), (0, 255, 0)).save(raw, format="PNG")
    out = bg.remove(raw.getvalue(), session=_DummySession(), max_size=50)
    assert isinstance(out, bytes)

    result = Image.open(io.BytesIO(out))
    assert result.size == (50, 25)


def test_output_format_webp_and_jpg() -> None:
    raw = io.BytesIO()
    Image.new("RGB", (40, 40), (0, 0, 255)).save(raw, format="PNG")
    raw_bytes = raw.getvalue()

    webp_out = bg.remove(
        raw_bytes, session=_DummySession(), output_format="webp", output_quality=80
    )
    assert isinstance(webp_out, bytes)
    assert Image.open(io.BytesIO(webp_out)).format == "WEBP"

    jpg_out = bg.remove(
        raw_bytes, session=_DummySession(), output_format="jpg", output_quality=85
    )
    assert isinstance(jpg_out, bytes)
    jpg_img = Image.open(io.BytesIO(jpg_out))
    assert jpg_img.format == "JPEG"
    assert jpg_img.mode == "RGB"


def test_doctor_command_runs() -> None:
    runner = CliRunner()
    result = runner.invoke(doctor_command)
    assert result.exit_code == 0
    assert "rembg version:" in result.output
    assert "ONNX providers:" in result.output
    assert "HEIC/HEIF/AVIF:" in result.output
    assert "Models directory:" in result.output


def test_trim_transparent_handles_empty_alpha() -> None:
    empty = Image.fromarray(np.zeros((20, 20, 4), dtype=np.uint8), mode="RGBA")
    assert bg.trim_transparent(empty, padding=2).size == (20, 20)
