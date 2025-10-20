#!/usr/bin/env python3
import numpy as np
import argparse
from pathlib import Path

def convert_csfile_to_iq(in_path, out_path, dtype_in="float32", dtype_out="uint8"):
    in_path = Path(in_path)
    out_path = Path(out_path)

    print(f"[info] Reading {in_path} as complex({dtype_in}) …")
    data = np.fromfile(in_path, dtype=dtype_in)
    if np.iscomplexobj(data):
        x = data
    else:
        # assume interleaved I,Q
        x = data[0::2] + 1j * data[1::2]

    print(f"[info] Loaded {len(x)} complex samples")

    # Normalize and convert to output dtype
    if np.issubdtype(np.dtype(dtype_in), np.floating):
        # float32 in range [-1,1] → uint8 0–255
        i = np.clip((np.real(x) * 127.5 + 127.5), 0, 255)
        q = np.clip((np.imag(x) * 127.5 + 127.5), 0, 255)
        iq = np.empty((i.size * 2,), dtype=np.uint8)
        iq[0::2], iq[1::2] = i.astype(np.uint8), q.astype(np.uint8)
    elif dtype_in in ("int16", "int8"):
        # Just rescale into uint8 range
        scale = 127.5 / np.iinfo(np.dtype(dtype_in)).max
        i = np.real(x) * scale + 127.5
        q = np.imag(x) * scale + 127.5
        iq = np.empty((i.size * 2,), dtype=np.uint8)
        iq[0::2], iq[1::2] = i.astype(np.uint8), q.astype(np.uint8)
    else:
        raise ValueError(f"Unsupported input dtype {dtype_in}")

    print(f"[ok] Writing {len(iq)//2} samples → {out_path}")
    iq.tofile(out_path)
    print("[done]")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert .csfile (complex samples) to HackRF-style .iq")
    parser.add_argument("input", help="Input .csfile path")
    parser.add_argument("output", help="Output .iq path")
    parser.add_argument("--dtype_in", default="float32", help="Input sample dtype (float32, int16, int8)")
    args = parser.parse_args()

    convert_csfile_to_iq(args.input, args.output, dtype_in=args.dtype_in)
