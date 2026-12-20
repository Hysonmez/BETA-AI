"""T3 Gemstone O1 (TIDL NPU) ile tam uyumlu Multi-Scale Residual TCN-2D modeli."""

from __future__ import annotations

import tensorflow as tf

from tid_v2.core.schema import FEATURE_DIM, TARGET_SEQ_LEN


def build_tcn_model(
    num_classes: int,
    seq_len: int = TARGET_SEQ_LEN,
    feature_dim: int = FEATURE_DIM,
    learning_rate: float = 1e-3,
    label_smoothing: float = 0.05,
) -> tf.keras.Model:
    """Yön-koruyucu Multi-Scale Residual TCN-2D mimarisini oluşturup derler.

    TIDL NPU uyumu için kesinlikle LSTM, GRU, BatchNormalization,
    LayerNormalization veya Attention katmanı içermez.
    """
    inputs = tf.keras.Input(
        shape=(seq_len, 1, feature_dim),
        dtype=tf.float32,
        name="tid_seq_input",
    )

    # Stem: Tüm eklem/hareket kanallarını 96 boyutlu ortak temsile izdüşür
    x = tf.keras.layers.Conv2D(96, (1, 1), padding="same", activation="relu", name="stem_conv")(inputs)
    x = tf.keras.layers.Dropout(0.15, name="stem_drop")(x)

    # Blok 1: Çok ölçekli zamansal evrişim (k=3 ve k=5) + residual (T=32 -> 16)
    b1_k3 = tf.keras.layers.Conv2D(48, (3, 1), padding="same", activation="relu", name="b1_k3")(x)
    b1_k5 = tf.keras.layers.Conv2D(48, (5, 1), padding="same", activation="relu", name="b1_k5")(x)
    b1_cat = tf.keras.layers.Concatenate(axis=-1, name="b1_concat")([b1_k3, b1_k5])
    b1_proj = tf.keras.layers.Conv2D(96, (1, 1), padding="same", activation="relu", name="b1_proj")(b1_cat)
    x = tf.keras.layers.Add(name="b1_add")([x, b1_proj])
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 1), name="b1_pool")(x)

    # Blok 2: Genişletilmiş (dilated) zamansal evrişim + residual (T=16 -> 8)
    b2 = tf.keras.layers.Conv2D(
        96, (3, 1), padding="same", dilation_rate=(2, 1), activation="relu", name="b2_d2"
    )(x)
    b2 = tf.keras.layers.Dropout(0.20, name="b2_drop")(b2)
    b2 = tf.keras.layers.Conv2D(96, (3, 1), padding="same", activation="relu", name="b2_c2")(b2)
    x = tf.keras.layers.Add(name="b2_add")([x, b2])
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 1), name="b2_pool")(x)

    # Blok 3: Tam hareket bağlamı + residual (T=8)
    skip3 = tf.keras.layers.Conv2D(128, (1, 1), padding="same", activation=None, name="b3_skip")(x)
    b3 = tf.keras.layers.Conv2D(
        128, (3, 1), padding="same", dilation_rate=(2, 1), activation="relu", name="b3_d2"
    )(x)
    b3 = tf.keras.layers.Dropout(0.20, name="b3_drop")(b3)
    b3 = tf.keras.layers.Conv2D(128, (3, 1), padding="same", activation="relu", name="b3_c2")(b3)
    x = tf.keras.layers.Add(name="b3_add")([skip3, b3])

    # Yön-koruyucu zamansal özet: hareketin baş/orta/son sırasını korur
    t_pyr = tf.keras.layers.AveragePooling2D(pool_size=(2, 1), name="head_tpool")(x)
    t_pyr = tf.keras.layers.Conv2D(32, (1, 1), padding="same", activation="relu", name="head_tproj")(t_pyr)
    t_pyr_flat = tf.keras.layers.Flatten(name="head_tflat")(t_pyr)
    t_gap = tf.keras.layers.GlobalAveragePooling2D(name="head_gap")(x)
    summary = tf.keras.layers.Concatenate(axis=-1, name="head_concat")([t_pyr_flat, t_gap])

    dense_units = 128 if int(num_classes) >= 12 else 64
    z = tf.keras.layers.Dropout(0.30, name="cls_drop1")(summary)
    z = tf.keras.layers.Dense(dense_units, activation="relu", name="cls_dense")(z)
    z = tf.keras.layers.Dropout(0.20, name="cls_drop2")(z)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="cls_probs")(z)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="tid_v2_ms_tcn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=float(label_smoothing)),
        metrics=["accuracy"],
    )
    return model
