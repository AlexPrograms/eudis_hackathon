import time, os, json, numpy as np, tensorflow as tf
from pathlib import Path
from tensorflow.keras.preprocessing import image
import iq_to_spectrogram as iq2spec

CAP_DIR = Path("captures")
FS = 2_000_000
THRESH = 0.80
MODEL = tf.keras.models.load_model("models/tiny_spec_cnn.keras")
CLASS_NAMES = json.load(open("models/class_names.json"))
SEEN = set()

def predict_png(png):
    img = image.load_img(png, target_size=(128,128))
    x = image.img_to_array(img)              # no /255
    x = np.expand_dims(x, 0)
    probs = MODEL.predict(x, verbose=0)[0]
    p_drone = float(probs[CLASS_NAMES.index("drone")])
    lab = CLASS_NAMES[int(np.argmax(probs))]
    verdict = "YES" if p_drone >= THRESH else "NO"
    print(f"{png.name:28s} -> {lab:10s} p_drone={p_drone:.3f}  Drone-like: {verdict}")
def process_iq(iqfile):
    png = iqfile.with_suffix(iqfile.suffix + ".png")
    iq2spec.save_spectrogram_png(iqfile, png, fs=FS, nfft=1024, dyn_range_db=80.0, dtype_str="u8")
    predict_png(png)

def main():
    CAP_DIR.mkdir(exist_ok=True)
    print(f"Watching {CAP_DIR.resolve()}  (THRESH={THRESH})")
    while True:
        for f in sorted(CAP_DIR.glob("*.iq")):
            if f not in SEEN and f.stat().st_size > 0:
                SEEN.add(f)
                try:
                    process_iq(f)
                except Exception as e:
                    print(f"[error] {f.name}: {e}")
        time.sleep(0.3)
if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES","")
    main()
