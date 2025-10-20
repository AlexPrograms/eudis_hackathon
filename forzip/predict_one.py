# predict_one.py
import sys, json, tempfile, os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from pathlib import Path

# import the converter (must be in same folder or PYTHONPATH)
import iq_to_spectrogram as iq2spec

MODEL_PATH = Path("models/tiny_spec_cnn.keras")
NAMES_PATH = Path("models/class_names.json")
IMG_SIZE = (128, 128)

def load_class_names():
    if NAMES_PATH.exists():
        with open(NAMES_PATH) as f:
            return json.load(f)
    print("WARN: models/class_names.json not found; using default names.")
    return ["background", "drone"]

def bar(p: float, width: int = 20) -> str:
    k = int(round(p * width))
    return "[" + "#" * k + "-" * (width - k) + "]"

def predict_png(png_path: Path, class_names, threshold: float):
    # Load once per call (simple, fine for POC)
    model = tf.keras.models.load_model(MODEL_PATH)

    # IMPORTANT: do NOT divide by 255 here because the model already has layers.Rescaling(1./255)
    img = image.load_img(png_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)              # shape (H, W, 3), values ~0..255
    x = np.expand_dims(x, 0)                 # shape (1, H, W, 3)

    probs = model.predict(x, verbose=0)[0]   # softmax
    top_idx = int(np.argmax(probs))
    top_label = class_names[top_idx]
    top_conf = float(probs[top_idx])

    print(f"\nFile: {png_path}")
    print(f"Prediction: {top_label}  (confidence={top_conf:.3f})\n")
    print("Class probabilities:")
    for name, p in zip(class_names, probs):
        print(f"  {name:<12} {bar(p)} {p:.3f}")

    # Thresholded summary
    if "drone" in class_names:
        p_drone = probs[class_names.index("drone")]
        verdict = "YES" if p_drone >= threshold else "NO"
        print(f"\nDrone-like RF: {verdict} (p={p_drone:.3f}, threshold={threshold:.2f})")

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_one.py <path/to/file.(png|iq)> [--fs 2000000] [--dtype u8] [--thresh 0.80]")
        sys.exit(1)

    # Cosmetic: silence TF/GPU chatter (optional)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    in_path = Path(sys.argv[1])
    if not MODEL_PATH.exists():
        print(f"ERROR: model not found at {MODEL_PATH}. Train & save first.")
        sys.exit(1)
    class_names = load_class_names()

    # Defaults
    fs = 2_000_000
    dtype = "u8"
    threshold = 0.80

    # Parse simple flags
    args = sys.argv[2:]
    if "--fs" in args:
        fs = int(args[args.index("--fs") + 1])
    if "--dtype" in args:
        dtype = args[args.index("--dtype") + 1]
    if "--thresh" in args:
        threshold = float(args[args.index("--thresh") + 1])

    if not in_path.exists():
        print(f"ERROR: input file not found: {in_path}")
        sys.exit(1)

    if in_path.suffix.lower() == ".png":
        print(f"[info] loading spectrogram PNG and running inference…")
        predict_png(in_path, class_names, threshold)
    elif in_path.suffix.lower() == ".iq":
        print(f"[info] converting IQ -> spectrogram with fs={fs} dtype={dtype} …")
        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / (in_path.name + ".png")
            iq2spec.save_spectrogram_png(
                iq_path=in_path, out_path=out_png, fs=fs,
                nfft=1024, dyn_range_db=80.0, dtype_str=dtype
            )
            print(f"[info] wrote temp spectrogram: {out_png}")
            print(f"[info] running inference…")
            predict_png(out_png, class_names, threshold)
    else:
        print("ERROR: input must be a .png (spectrogram) or .iq (raw I/Q).")
        sys.exit(1)

if __name__ == "__main__":
    main()
