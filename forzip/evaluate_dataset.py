import os, json, numpy as np, tensorflow as tf
from tensorflow.keras.preprocessing import image
from glob import glob
model = tf.keras.models.load_model("models/tiny_spec_cnn.keras")
class_names = json.load(open("models/class_names.json"))
IMG_SIZE = (128,128)
def predict(p):
    img = image.load_img(p, target_size=IMG_SIZE)
    x = image.img_to_array(img)          # DO NOT /255 (model rescales internally)
    x = np.expand_dims(x, 0)
    return model.predict(x, verbose=0)[0]
y_true, y_pred = [], []
for i, cname in enumerate(class_names):
    for p in glob(os.path.join("data", cname, "*.png")):
        probs = predict(p)
        y_true.append(i); y_pred.append(int(np.argmax(probs)))
y_true, y_pred = np.array(y_true), np.array(y_pred)
acc = (y_true == y_pred).mean() if len(y_true) else 0.0
print(f"Samples: {len(y_true)}, Accuracy: {acc:.3f}")
k = len(class_names); cm = np.zeros((k,k), dtype=int)
for t,p in zip(y_true,y_pred): cm[t,p]+=1
print("Confusion matrix (rows=true, cols=pred):")
print(cm); print("Class order:", class_names)
