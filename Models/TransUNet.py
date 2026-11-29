import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, filters, n_convs=2, name="cb"):
    for i in range(n_convs):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv{i+1}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i+1}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i+1}")(x)
    return x


def mlp_block(x, embed_dim, mlp_dim, drop_rate=0.0, name="mlp"):
    # Dense1: embed_dim -> mlp_dim
    x = layers.Dense(mlp_dim, activation="gelu", name=f"{name}_fc1")(x)
    if drop_rate and drop_rate > 0:
        x = layers.Dropout(drop_rate, name=f"{name}_drop1")(x)

    # Dense2: mlp_dim -> embed_dim (balik supaya residual bisa Add)
    x = layers.Dense(embed_dim, name=f"{name}_fc2")(x)
    if drop_rate and drop_rate > 0:
        x = layers.Dropout(drop_rate, name=f"{name}_drop2")(x)
    return x


def transformer_block(x, embed_dim, num_heads, mlp_dim, drop_rate=0.0, name="tr"):
    # PreNorm + MHA
    x1 = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln1")(x)
    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=max(1, embed_dim // num_heads),
        dropout=drop_rate,
        name=f"{name}_mha",
    )(x1, x1)
    x = layers.Add(name=f"{name}_add1")([x, attn])

    # PreNorm + MLP
    x2 = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ln2")(x)
    mlp = mlp_block(x2, embed_dim=embed_dim, mlp_dim=mlp_dim, drop_rate=drop_rate, name=f"{name}_mlp")
    x = layers.Add(name=f"{name}_add2")([x, mlp])
    return x


class AddPositionEmbedding(layers.Layer):
    """
    Position embedding yang aman di Keras graph.
    """
    def __init__(self, n_tokens, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.n_tokens = n_tokens
        self.embed_dim = embed_dim
        self.pos_emb = layers.Embedding(input_dim=n_tokens, output_dim=embed_dim)

    def call(self, x):
        positions = tf.range(start=0, limit=self.n_tokens, delta=1)
        pos = self.pos_emb(positions)          # (n_tokens, embed_dim)
        pos = tf.expand_dims(pos, axis=0)      # (1, n_tokens, embed_dim)
        return x + pos

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_tokens": self.n_tokens, "embed_dim": self.embed_dim})
        return cfg


class ResizeLike(layers.Layer):
    """
    Resize x ke ukuran spatial tensor reference (skip).
    Aman buat beda 1 pixel karena rounding.
    """
    def __init__(self, method="bilinear", **kwargs):
        super().__init__(**kwargs)
        self.method = method

    def call(self, inputs):
        x, ref = inputs
        target_h = tf.shape(ref)[1]
        target_w = tf.shape(ref)[2]
        return tf.image.resize(x, size=(target_h, target_w), method=self.method)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"method": self.method})
        return cfg


def build_transunet_2d(
    input_shape=(128, 128, 1),
    num_classes=1,                 # 1 untuk biner, 2 untuk 2 kelas
    output_activation="sigmoid",   # sigmoid untuk biner, softmax untuk 2 kelas
    base_filters=16,
    encoder_convs=(2, 2, 2, 2),
    patch_size=2,
    embed_dim=128,
    transformer_depth=3,
    num_heads=4,
    mlp_dim=256,
    drop_rate=0.0,
):
    inputs = layers.Input(shape=input_shape, name="input")
    x = inputs

    skips = []
    filters_list = [base_filters * (2 ** i) for i in range(len(encoder_convs))]

    # Encoder CNN
    for stage, (filters, n_convs) in enumerate(zip(filters_list, encoder_convs), start=1):
        x = conv_block(x, filters, n_convs=n_convs, name=f"enc{stage}")
        skips.append(x)
        x = layers.MaxPooling2D(pool_size=2, name=f"enc{stage}_pool")(x)

    # Bottleneck conv
    x = conv_block(x, filters_list[-1] * 2, n_convs=2, name="bottleneck")

    # Patch embedding dari bottleneck
    h = x.shape[1]
    w = x.shape[2]
    if h is None or w is None:
        raise ValueError("input_shape harus fixed, contoh (128,128,1).")

    if (h % patch_size) != 0 or (w % patch_size) != 0:
        raise ValueError("Bottleneck H dan W harus habis dibagi patch_size. Coba patch_size=1 atau ubah depth encoder.")

    patch_tokens = layers.Conv2D(
        filters=embed_dim,
        kernel_size=patch_size,
        strides=patch_size,
        padding="valid",
        name="patch_embed",
    )(x)  # (B, Hn, Wn, embed_dim)

    hn = patch_tokens.shape[1]
    wn = patch_tokens.shape[2]
    n_tokens = int(hn * wn)

    tokens = layers.Reshape((n_tokens, embed_dim), name="tokens_reshape")(patch_tokens)
    tokens = AddPositionEmbedding(n_tokens=n_tokens, embed_dim=embed_dim, name="pos_add")(tokens)

    # Transformer encoder
    for i in range(transformer_depth):
        tokens = transformer_block(
            tokens,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            drop_rate=drop_rate,
            name=f"tr{i+1}",
        )

    tokens = layers.LayerNormalization(epsilon=1e-6, name="tr_out_ln")(tokens)

    # Tokens -> feature map
    x = layers.Reshape((hn, wn, embed_dim), name="tokens_to_map")(tokens)

    # Project setelah transformer
    x = layers.Conv2D(filters_list[-1] * 2, 3, padding="same", use_bias=False, name="post_tr_conv")(x)
    x = layers.BatchNormalization(name="post_tr_bn")(x)
    x = layers.Activation("relu", name="post_tr_relu")(x)

    # Balikin resolusi patch embedding
    if patch_size > 1:
        x = layers.UpSampling2D(size=patch_size, interpolation="bilinear", name="up_patch")(x)

    # Decoder
    for stage, filters in enumerate(reversed(filters_list), start=1):
        skip = skips.pop()

        x = layers.UpSampling2D(size=2, interpolation="bilinear", name=f"dec{stage}_up")(x)
        x = ResizeLike(name=f"dec{stage}_resize")([x, skip])

        x = layers.Concatenate(name=f"dec{stage}_cat")([x, skip])
        x = conv_block(x, filters, n_convs=2, name=f"dec{stage}")

    # Head
    outputs = layers.Conv2D(num_classes, 1, padding="same", activation=output_activation, name="seg_head")(x)

    return Model(inputs, outputs, name="TransUNet2D")


# Quick test:
# model = build_transunet_2d(
#     input_shape=(128,128,1),
#     num_classes=1,
#     output_activation="sigmoid",
#     base_filters=16,
#     embed_dim=128,
#     transformer_depth=3,
#     num_heads=4,
#     mlp_dim=256,
#     patch_size=2,
# )
# model.summary()
