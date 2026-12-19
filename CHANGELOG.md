# Changelog (blckluxo/rembg fork)

All notable changes relative to `danielgatis/rembg` upstream.

## Unreleased

### Added
- **Optional native HEIC/HEIF/AVIF support (`rembg[heif]`):**
  - Added `rembg/image_formats.py` to detect and lazily register `pillow-heif` across `i`, `p`, `b`, `s`, and the Python API.
  - Added actionable error message when HEIC/HEIF/AVIF input is passed without `pillow-heif` installed.
  - Added warning in `rembg p` when HEIF files are skipped due to missing `pillow-heif`.
- **CLI post-processing & export flags (`rembg i` and `rembg p`):**
  - `-t` / `--trim` and `--trim-padding N` to crop transparent margins around the subject.
  - `-f` / `--format [png|webp|jpg]` and `-q` / `--quality [1..100]` for direct web-ready export.
  - `--max-size N` to downscale output proportionally.
- **Batch folder improvements (`rembg p`):**
  - `-r` / `--recursive` to preserve input subfolder structure in the output directory.
  - End-of-run summary reporting processed, skipped, errors, and elapsed time.
- **Diagnostics command (`rembg doctor`):**
  - Prints versions, available ONNX Runtime providers, `pillow-heif` status, and cached models with disk usage.
- **Tests & CI:**
  - Added `tests/test_heif_support.py` (runs without downloading multi-hundred-MB ONNX models).
  - Added GitHub Actions workflow `.github/workflows/ci.yml` for Ubuntu and Windows on Python 3.12.
