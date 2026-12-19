import pathlib
import sys

import click
import onnxruntime as ort  # type: ignore[import-untyped]
from PIL import Image

from .. import __version__
from ..image_formats import register_heif_support
from ..sessions.base import BaseSession


def _format_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


@click.command(name="doctor", help="show environment, backend and model diagnostics")
def doctor_command() -> None:
    """Print diagnostics for Python, rembg, ONNX Runtime, HEIC support, and cached models."""
    click.echo(f"rembg version:      {__version__}")
    click.echo(f"Python version:     {sys.version.split()[0]}")
    click.echo(f"Pillow version:     {Image.__version__ if hasattr(Image, '__version__') else 'unknown'}")

    providers = ort.get_available_providers()
    click.echo(f"ONNX providers:     {', '.join(providers)}")

    if register_heif_support():
        try:
            import pillow_heif  # type: ignore[import-untyped]

            heif_ver = getattr(pillow_heif, "__version__", "installed")
        except ImportError:
            heif_ver = "installed"
        click.echo(f"HEIC/HEIF/AVIF:     OK (pillow-heif {heif_ver})")
    else:
        click.echo(
            'HEIC/HEIF/AVIF:     MISSING (install with: pip install "rembg[heif]")'
        )

    models_root = pathlib.Path(BaseSession.rembg_home()) / "models"
    click.echo(f"Models directory:   {models_root}")

    if models_root.exists():
        files = sorted(p for p in models_root.rglob("*") if p.is_file())
        if files:
            click.echo("Cached models:")
            for f in files:
                rel = f.relative_to(models_root)
                click.echo(f"  - {rel} ({_format_size(f.stat().st_size)})")
        else:
            click.echo("Cached models:      (none)")
    else:
        click.echo("Cached models:      (none)")
