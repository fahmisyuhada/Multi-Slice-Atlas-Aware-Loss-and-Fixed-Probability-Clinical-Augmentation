import tensorflow as tf
from tensorflow.keras import layers, Model

# ----------------------------
# 1) Instance Normalization (batch kecil friendly)
# ----------------------------
class InstanceNorm(layers.Layer):
    def __init__(self, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        ch = int(input_shape[-1])
        self.gamma = self.add_weight(
            name="gamma", shape=(ch,), initializer="ones", trainable=True
        )
        self.beta = self.add_weight(
            name="beta", shape=(ch,), initializer="zeros", trainable=True
        )

    def call(self, x):
        mean, var = tf.nn.moments(x, axes=[1, 2], keepdims=True)
        x = (x - mean) / tf.sqrt(var + self.epsilon)
        return x * self.gamma + self.beta


def conv_norm_lrelu(x, out_ch, k=3, s=1, use_bias=False):
    x = layers.Conv2D(out_ch, k, strides=s, padding="same", use_bias=use_bias,
                      kernel_initializer="he_normal")(x)
    x = InstanceNorm()(x)
    x = layers.LeakyReLU(alpha=0.01)(x)
    return x


# ----------------------------
# 2) Residual block (basic nnU Net-ish)
# ----------------------------
def residual_block(x, out_ch, k=3):
    in_ch = int(x.shape[-1])

    y = conv_norm_lrelu(x, out_ch, k=k, s=1)
    y = layers.Conv2D(out_ch, k, padding="same", use_bias=False,
                      kernel_initializer="he_normal")(y)
    y = InstanceNorm()(y)

    if in_ch != out_ch:
        skip = layers.Conv2D(out_ch, 1, padding="same", use_bias=False,
                             kernel_initializer="he_normal")(x)
        skip = InstanceNorm()(skip)
    else:
        skip = x

    out = layers.Add()([skip, y])
    out = layers.LeakyReLU(alpha=0.01)(out)
    return out


# ----------------------------
# 3) Down / Up sampling blocks
# ----------------------------
def downsample_block(x, out_ch, n_blocks=2):
    # strided conv for downsample
    x = conv_norm_lrelu(x, out_ch, k=3, s=2)
    for _ in range(n_blocks):
        x = residual_block(x, out_ch, k=3)
    return x

def upsample_block(x, skip, out_ch, n_blocks=2):
    x = layers.Conv2DTranspose(out_ch, 2, strides=2, padding="same",
                               kernel_initializer="he_normal")(x)
    x = layers.Concatenate(axis=-1)([skip, x])
    for _ in range(n_blocks):
        x = residual_block(x, out_ch, k=3)
    return x

def build_nnunet2d(
    input_shape=(128, 128, 1),
    num_classes=1,
    base_features=32,
    n_stages=4,
    blocks_per_stage=(2, 2, 2, 2),
    deep_supervision=True,
    dropout=0.0
):
    """
    n_stages=4 artinya:
    - encoder: stage0 (no down), stage1, stage2, stage3
    - bottleneck setelah stage3
    - decoder: 3 kali up (kembali ke resolusi awal)
    """

    assert len(blocks_per_stage) == n_stages, "blocks_per_stage length harus sama dengan n_stages"

    inp = layers.Input(shape=input_shape)

    # Stem (stage 0, resolusi penuh)
    x = conv_norm_lrelu(inp, base_features, k=3, s=1)
    for _ in range(blocks_per_stage[0]):
        x = residual_block(x, base_features)

    skips = [x]
    feats = base_features

    # Encoder stages (downsampling)
    for s in range(1, n_stages):
        feats *= 2
        x = downsample_block(x, feats, n_blocks=blocks_per_stage[s])
        if dropout > 0:
            x = layers.Dropout(dropout)(x)
        skips.append(x)

    # Bottleneck (sedikit lebih dalam)
    feats *= 2
    x = conv_norm_lrelu(x, feats, k=3, s=2)
    x = residual_block(x, feats)
    x = residual_block(x, feats)

    # Decoder (upsampling)
    outputs = []
    for s in reversed(range(n_stages)):  # s = n_stages-1 ... 0
        out_ch = base_features * (2 ** s)
        x = layers.Conv2DTranspose(out_ch, 2, strides=2, padding="same",
                                   kernel_initializer="he_normal")(x)
        x = layers.Concatenate(axis=-1)([skips[s], x])

        for _ in range(blocks_per_stage[s]):
            x = residual_block(x, out_ch)

        # Deep supervision heads dari beberapa level decoder
        if deep_supervision and s > 0:
            # output intermediate, di-upsample ke resolusi full
            head = layers.Conv2D(num_classes, 1, padding="same")(x)
            scale = 2 ** s
            head = layers.UpSampling2D(size=(scale, scale), interpolation="bilinear")(head)
            outputs.append(head)

    # Final head
    logits = layers.Conv2D(num_classes, 1, padding="same")(x)

    if num_classes == 1:
        final = layers.Activation("sigmoid", name="out")(logits)
        if deep_supervision:
            # sigmoid juga untuk deep heads
            ds = [layers.Activation("sigmoid")(o) for o in outputs]
            return Model(inp, [final] + ds, name="NNUNet2D_DS")
        return Model(inp, final, name="NNUNet2D")
    else:
        final = layers.Activation("softmax", name="out")(logits)
        if deep_supervision:
            ds = [layers.Activation("softmax")(o) for o in outputs]
            return Model(inp, [final] + ds, name="NNUNet2D_DS")
        return Model(inp, final, name="NNUNet2D")
