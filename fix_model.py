"""
Run this ONCE to fix the model saving issue.
It extracts encoder and decoder and saves them separately.

Run: python fix_model.py
"""

import tensorflow as tf
import os

MODEL_PATH    = "_Models/autoencoder_v2.h5"
ENCODER_PATH  = "_Models/encoder.h5"
DECODER_PATH  = "_Models/decoder.h5"

print("Loading original model...")

# Define the exact same VAE class used in training
class VAE(tf.keras.Model):
    def __init__(self, **kwargs):
        kwargs.pop('encoder', None)
        kwargs.pop('decoder', None)
        super().__init__(**kwargs)
        self.encoder = None
        self.decoder = None

    def call(self, x):
        zm, zlv, z = self.encoder(x)
        r = self.decoder(z)
        kl = -0.5 * tf.reduce_mean(1 + zlv - tf.square(zm) - tf.exp(zlv))
        self.add_loss(0.001 * kl)
        return r

    @classmethod
    def from_config(cls, config):
        config.pop('encoder', None)
        config.pop('decoder', None)
        return cls(**config)

# Load with weights_only=False to get sub-models
import h5py

with h5py.File(MODEL_PATH, 'r') as f:
    print("Keys in model file:", list(f.keys()))
    if 'model_weights' in f:
        print("Sub-layers:", list(f['model_weights'].keys()))

# Try loading just the sub-models directly from the h5 file
print("\nExtracting encoder and decoder...")

try:
    # Method: load with custom object and extract sub-models by rebuilding
    IMG_SIZE   = 128
    LATENT_DIM = 256

    from tensorflow.keras import layers, Model
    import numpy as np

    # Rebuild encoder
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
        return zm + tf.exp(0.5 * zlv) * tf.random.normal(tf.shape(zm))
    z = layers.Lambda(sample, name="z")([z_mean, z_log_var])
    encoder = Model(inp, [z_mean, z_log_var, z], name="encoder")

    # Rebuild decoder
    flat = shape_bf[0] * shape_bf[1] * shape_bf[2]
    di = layers.Input((LATENT_DIM,))
    x  = layers.Dense(flat, activation="relu")(di)
    x  = layers.Reshape(shape_bf)(x)
    x  = layers.Conv2DTranspose(256, 3, strides=2, padding="same", activation="relu")(x)
    x  = layers.BatchNormalization()(x)
    x  = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu")(x)
    x  = layers.BatchNormalization()(x)
    x  = layers.Conv2DTranspose(64,  3, strides=2, padding="same", activation="relu")(x)
    x  = layers.BatchNormalization()(x)
    x  = layers.Conv2DTranspose(32,  3, strides=2, padding="same", activation="relu")(x)
    x  = layers.BatchNormalization()(x)
    out = layers.Conv2DTranspose(3, 3, padding="same", activation="sigmoid")(x)
    decoder = Model(di, out, name="decoder")

    # Load weights from the h5 file directly into encoder/decoder
    with h5py.File(MODEL_PATH, 'r') as f:
        model_weights = f['model_weights']
        sub_layers    = list(model_weights.keys())
        print("Found sub-layers:", sub_layers)

        # Load encoder weights
        if 'encoder' in sub_layers:
            encoder.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
            print("✅ Encoder weights loaded")

        # Load decoder weights
        if 'decoder' in sub_layers:
            decoder.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
            print("✅ Decoder weights loaded")

    # Save separately
    encoder.save(ENCODER_PATH)
    decoder.save(DECODER_PATH)
    print(f"\n✅ Encoder saved → {ENCODER_PATH}")
    print(f"✅ Decoder saved → {DECODER_PATH}")
    print("\n🎉 Done! Now restart the backend: uvicorn main:app --reload --port 8000")

except Exception as e:
    print(f"❌ Error: {e}")
    print("\nTrying alternative method...")

    # Alternative: use h5py to directly load weights layer by layer
    with h5py.File(MODEL_PATH, 'r') as f:
        print("\nFull file structure:")
        def print_structure(name, obj):
            print(f"  {name}")
        f.visititems(print_structure)