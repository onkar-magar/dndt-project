"""
DefectVision AI — Model Trainer
================================
Run ONCE before starting the backend:
    python train_model.py
"""
import os, json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks
from sklearn.model_selection import train_test_split
from PIL import Image

IMG_SIZE     = 128
BATCH_SIZE   = 16
EPOCHS       = 60
LATENT_DIM   = 256
DATA_DIR     = "_Data"
MODEL_PATH   = "_Models/autoencoder_v2.h5"
THR_PATH     = "_Models/threshold.json"

os.makedirs("_Models", exist_ok=True)

def load_images(folder):
    images, valid = [], (".jpg",".jpeg",".png",".bmp")
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(valid):
                try:
                    img = Image.open(os.path.join(root, f)).convert("RGB").resize((IMG_SIZE,IMG_SIZE))
                    images.append(np.array(img)/255.0)
                except: pass
    return np.array(images, dtype=np.float32)

print(" Loading dataset…")
X = load_images(DATA_DIR)
print(f"   {len(X)} images loaded — shape {X.shape}")
X_train, X_val = train_test_split(X, test_size=0.15, random_state=42)

# ── CVAE ──────────────────────────────────────────────────────────────────
def build_cvae():
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(32,  3, strides=2, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64,  3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    shape_bf = x.shape[1:]
    x = layers.Flatten()(x)
    z_mean    = layers.Dense(LATENT_DIM, name="z_mean")(x)
    z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
    def sample(args):
        zm, zlv = args
        return zm + tf.exp(0.5*zlv)*tf.random.normal(tf.shape(zm))
    z = layers.Lambda(sample, name="z")([z_mean, z_log_var])
    encoder = Model(inp, [z_mean, z_log_var, z], name="encoder")

    di = layers.Input((LATENT_DIM,))
    flat = shape_bf[0]*shape_bf[1]*shape_bf[2]
    x = layers.Dense(flat, activation="relu")(di)
    x = layers.Reshape(shape_bf)(x)
    x = layers.Conv2DTranspose(256,3,strides=2,padding="same",activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(128,3,strides=2,padding="same",activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(64, 3,strides=2,padding="same",activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2DTranspose(32, 3,strides=2,padding="same",activation="relu")(x)
    x = layers.BatchNormalization()(x)
    out = layers.Conv2DTranspose(3,3,padding="same",activation="sigmoid")(x)
    decoder = Model(di, out, name="decoder")

    class VAE(Model):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
        def call(self, x):
            zm, zlv, z = self.encoder(x)
            r = self.decoder(z)
            kl = -0.5*tf.reduce_mean(1+zlv-tf.square(zm)-tf.exp(zlv))
            self.add_loss(0.001*kl)
            return r
    return VAE()

print("  Building model…")
vae = build_cvae()
vae.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
vae.build((None,IMG_SIZE,IMG_SIZE,3))

cb = [
    callbacks.EarlyStopping(patience=8, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=4),
    callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True),
]

print(" Training…")
vae.fit(X_train, X_train, validation_data=(X_val,X_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cb, verbose=1)

print("🔧 Calibrating threshold…")
recons = vae.predict(X_val, verbose=0)
errors = np.mean(np.abs(X_val - recons), axis=(1,2,3))
thr = float(np.mean(errors) + 2.5*np.std(errors))
with open(THR_PATH,"w") as f:
    json.dump({"threshold":thr,"mean":float(errors.mean()),"std":float(errors.std())},f)

print(f" Done!  threshold={thr:.5f}  model saved → {MODEL_PATH}")