# iq_to_spectrogram.py
# Create clean, model-friendly spectrogram PNGs from HackRF-style I/Q files.
# - Assumes interleaved unsigned 8-bit I/Q (0..255) with 128 = zero.
# - Produces grayscale 128x128 PNGs (no axes/text), fixed 80 dB dynamic range.
# Usage:
#   python iq_to_spectrogram.py <in.iq> <out.png> --fs 2000000
# Optional args: --nfft 1024 --dyn_range_db 80 --dtype u8

import argparse
import numpy as np
from scipy import signal
from pathlib import Path
from PIL import Image

DTYPE_MAP = {
    "u8": np.uint8,   # HackRF default (0..255, 128 as zero)
    "i8": np.int8,
    "i16": np.int16,
    "f32": np.float32,
}

def iq_file_to_complex(path: Path, dtype_str: str = "u8") -> np.ndarray:
    """Load interleaved I/Q samples and return complex baseband in float32 (-1..1)."""
    if dtype_str not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Use one of: {list(DTYPE_MAP)}")
    dtype = DTYPE_MAP[dtype_str]

    raw = np.fromfile(path, dtype=dtype)
    if raw.size < 2:
        raise ValueError(f"File too small or empty: {path}")
    if raw.size % 2 != 0:
        raw = raw[:-1]

    if dtype_str == "u8":
        I = raw[0::2].astype(np.float32)
        Q = raw[1::2].astype(np.float32)
        I = (I - 128.0) / 128.0
        Q = (Q - 128.0) / 128.0
    elif dtype_str == "i8":
        I = raw[0::2].astype(np.float32) / 128.0
        Q = raw[1::2].astype(np.float32) / 128.0
    elif dtype_str == "i16":
        I = raw[0::2].astype(np.float32) / 32768.0
        Q = raw[1::2].astype(np.float32) / 32768.0
    elif dtype_str == "f32":
        I = raw[0::2].astype(np.float32)
        Q = raw[1::2].astype(np.float32)
    else:
        raise ValueError("Unhandled dtype")

    return I + 1j * Q

def spectrogram_from_complex(x: np.ndarray, fs: int, nfft: int = 1024, noverlap: int | None = None) -> np.ndarray:
    """Return spectrogram in dB (2-sided, correct for complex baseband)."""
    if noverlap is None:
        noverlap = nfft // 2
    # Two-sided for complex IQ (silences the one-sided warning)
    _, _, Sxx = signal.spectrogram(
        x,
        fs=fs,
        window="hann",
        nperseg=nfft,
        noverlap=noverlap,
        mode="magnitude",
        return_onesided=False,
        detrend=False,
    )
    Sdb = 20 * np.log10(Sxx + 1e-12)
    return Sdb

def spectrogram_to_png(
    Sdb: np.ndarray,
    out_path: Path,
    dyn_range_db: float = 80.0,
    out_size: tuple[int, int] = (128, 128),
):
    """Clamp/normalize to dyn_range_db, convert to grayscale PNG (flipped vertically), resized."""
    hi = float(np.max(Sdb))
    Sdb = np.clip(Sdb, hi - dyn_range_db, hi)

    S01 = (Sdb - (hi - dyn_range_db)) / dyn_range_db
    S01 = np.clip(S01, 0.0, 1.0)
    S255 = (S01 * 255.0).astype(np.uint8)

    # flip vertically so low freq is at bottom (typical spectrogram view)
    img = Image.fromarray(np.flipud(S255), mode="L")
    img = img.resize(out_size, resample=Image.BILINEAR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)

def save_spectrogram_png(
    iq_path: Path,
    out_path: Path,
    fs: int,
    nfft: int = 1024,
    dyn_range_db: float = 80.0,
    dtype_str: str = "u8",
):
    """Convenience wrapper: load IQ -> spectrogram dB -> PNG."""
    x = iq_file_to_complex(iq_path, dtype_str=dtype_str)
    Sdb = spectrogram_from_complex(x, fs=fs, nfft=nfft)
    spectrogram_to_png(Sdb, out_path, dyn_range_db=dyn_range_db, out_size=(128, 128))

def main():
    ap = argparse.ArgumentParser(description="Convert I/Q file to clean spectrogram PNG")
    ap.add_argument("iq", type=Path, help="Input I/Q file (e.g., captures/file.iq)")
    ap.add_argument("png", type=Path, help="Output PNG path (e.g., spects/file.iq.png)")
    ap.add_argument("--fs", type=int, required=True, help="Sample rate in Hz (e.g., 2000000)")
    ap.add_argument("--nfft", type=int, default=1024, help="FFT size (default: 1024)")
    ap.add_argument("--dyn_range_db", type=float, default=80.0, help="Dynamic range in dB (default: 80)")
    ap.add_argument("--dtype", type=str, default="u8", choices=list(DTYPE_MAP), help="I/Q sample dtype (default: u8)")
    args = ap.parse_args()

    save_spectrogram_png(
        iq_path=args.iq,
        out_path=args.png,
        fs=args.fs,
        nfft=args.nfft,
        dyn_range_db=args.dyn_range_db,
        dtype_str=args.dtype,
    )
    print(f"[ok] wrote spectrogram -> {args.png}")

if __name__ == "__main__":
    main()
