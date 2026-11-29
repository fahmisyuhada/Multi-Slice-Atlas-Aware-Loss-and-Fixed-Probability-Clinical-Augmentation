import tensorflow as tf
from tensorflow.keras import layers, Model


# -------------------------
# MLP
# -------------------------
class MLP(layers.Layer):
    def __init__(self, hidden_dim, out_dim, drop=0.0, **kwargs):
        super().__init__(**kwargs)
        self.fc1 = layers.Dense(hidden_dim)
        self.act = layers.Activation(tf.keras.activations.gelu)
        self.drop1 = layers.Dropout(drop)
        self.fc2 = layers.Dense(out_dim)
        self.drop2 = layers.Dropout(drop)

    def call(self, x, training=None):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x, training=training)
        x = self.fc2(x)
        x = self.drop2(x, training=training)
        return x


# -------------------------
# Patch Embedding
# -------------------------
class PatchEmbedding(layers.Layer):
    def __init__(self, patch_size=4, embed_dim=96, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = layers.Conv2D(
            embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="same"
        )
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def call(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
        })
        return config


# -------------------------
# Downsample (Patch Merging)
# -------------------------
class PatchMerging(layers.Layer):
    def __init__(self, out_dim, **kwargs):
        super().__init__(**kwargs)
        self.out_dim = out_dim
        self.reduction = layers.Conv2D(
            out_dim,
            kernel_size=2,
            strides=2,
            padding="same"
        )
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def call(self, x):
        x = self.reduction(x)
        x = self.norm(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"out_dim": self.out_dim})
        return config


# -------------------------
# Upsample (Patch Expanding)
# -------------------------
class PatchExpanding(layers.Layer):
    def __init__(self, out_dim, **kwargs):
        super().__init__(**kwargs)
        self.out_dim = out_dim
        self.up = layers.UpSampling2D(size=(2, 2), interpolation="nearest")
        self.proj = layers.Conv2D(out_dim, kernel_size=1, padding="same")
        self.norm = layers.LayerNormalization(epsilon=1e-5)

    def call(self, x):
        x = self.up(x)
        x = self.proj(x)
        x = self.norm(x)
        return x

    def get_config(self):
        config = super().get_config()
        config.update({"out_dim": self.out_dim})
        return config


# -------------------------
# Real Window Self-Attention
# -------------------------
class WindowSelfAttention(layers.Layer):
    def __init__(
        self,
        dim,
        num_heads=4,
        window_size=4,
        attn_drop=0.0,
        proj_drop=0.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop

        key_dim = max(1, dim // num_heads)

        self.mha = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=attn_drop
        )

        self.proj = layers.Dense(dim)
        self.drop = layers.Dropout(proj_drop)

    def call(self, x, training=None):
        # x: (B, H, W, C)
        B = tf.shape(x)[0]
        H = tf.shape(x)[1]
        W = tf.shape(x)[2]
        C = tf.shape(x)[3]

        ws = self.window_size

        # Pad feature map if H or W is not divisible by window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws

        x = tf.pad(
            x,
            paddings=[
                [0, 0],
                [0, pad_h],
                [0, pad_w],
                [0, 0]
            ]
        )

        Hp = tf.shape(x)[1]
        Wp = tf.shape(x)[2]

        # Partition into non-overlapping windows
        # (B, Hp, Wp, C) -> (B, Hp/ws, ws, Wp/ws, ws, C)
        x = tf.reshape(
            x,
            [B, Hp // ws, ws, Wp // ws, ws, C]
        )

        # (B, Hp/ws, Wp/ws, ws, ws, C)
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])

        # Merge windows into batch dimension
        # (B*num_windows, ws*ws, C)
        windows = tf.reshape(x, [-1, ws * ws, C])

        # Self-attention is performed only inside each local window
        attn_windows = self.mha(
            windows,
            windows,
            training=training
        )

        attn_windows = self.proj(attn_windows)
        attn_windows = self.drop(attn_windows, training=training)

        # Reverse window partition
        x = tf.reshape(
            attn_windows,
            [B, Hp // ws, Wp // ws, ws, ws, C]
        )

        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        x = tf.reshape(x, [B, Hp, Wp, C])

        # Remove padding
        x = x[:, :H, :W, :]

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "attn_drop": self.attn_drop,
            "proj_drop": self.proj_drop,
        })
        return config


# -------------------------
# Swin Block
# LN -> Window Attention -> Residual
# LN -> MLP -> Residual
# -------------------------
class SwinBlock(layers.Layer):
    def __init__(
        self,
        dim,
        num_heads=4,
        window_size=4,
        mlp_ratio=4.0,
        drop=0.0,
        attn_drop=0.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.drop = drop
        self.attn_drop = attn_drop

        self.norm1 = layers.LayerNormalization(epsilon=1e-5)

        self.attn = WindowSelfAttention(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            attn_drop=attn_drop,
            proj_drop=drop
        )

        self.norm2 = layers.LayerNormalization(epsilon=1e-5)

        self.mlp = MLP(
            hidden_dim=int(dim * mlp_ratio),
            out_dim=dim,
            drop=drop
        )

    def call(self, x, training=None):
        # Attention branch
        shortcut = x
        x1 = self.norm1(x)
        x1 = self.attn(x1, training=training)
        x = shortcut + x1

        # MLP branch
        shortcut = x
        x2 = self.norm2(x)

        B = tf.shape(x2)[0]
        H = tf.shape(x2)[1]
        W = tf.shape(x2)[2]
        C = tf.shape(x2)[3]

        tokens = tf.reshape(x2, [B, H * W, C])
        tokens = self.mlp(tokens, training=training)
        x2 = tf.reshape(tokens, [B, H, W, C])

        x = shortcut + x2
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "mlp_ratio": self.mlp_ratio,
            "drop": self.drop,
            "attn_drop": self.attn_drop,
        })
        return config


def swin_stage(
    x,
    dim,
    depth,
    num_heads,
    window_size=4,
    drop=0.0,
    attn_drop=0.0,
    name="stage"
):
    for i in range(depth):
        x = SwinBlock(
            dim=dim,
            num_heads=num_heads,
            window_size=window_size,
            drop=drop,
            attn_drop=attn_drop,
            name=f"{name}_blk{i}"
        )(x)
    return x


# -------------------------
# Swin-UNet Framework
# -------------------------
def SwinUNet(
    input_shape=(128, 128, 1),
    num_classes=1,
    patch_size=4,
    embed_dim=48,
    depths=(2, 2, 2, 2),
    num_heads=(2, 4, 8, 8),
    window_size=4,
    drop=0.0,
    attn_drop=0.0,
):
    inputs = layers.Input(shape=input_shape)

    # Patch embedding
    x0 = PatchEmbedding(
        patch_size=patch_size,
        embed_dim=embed_dim,
        name="patch_embed"
    )(inputs)

    # Encoder
    x1 = swin_stage(
        x0,
        dim=embed_dim,
        depth=depths[0],
        num_heads=num_heads[0],
        window_size=window_size,
        drop=drop,
        attn_drop=attn_drop,
        name="enc1"
    )
    d1 = PatchMerging(out_dim=embed_dim * 2, name="down1")(x1)

    x2 = swin_stage(
        d1,
        dim=embed_dim * 2,
        depth=depths[1],
        num_heads=num_heads[1],
        window_size=window_size,
        drop=drop,
        attn_drop=attn_drop,
        name="enc2"
    )
    d2 = PatchMerging(out_dim=embed_dim * 4, name="down2")(x2)

    x3 = swin_stage(
        d2,
        dim=embed_dim * 4,
        depth=depths[2],
        num_heads=num_heads[2],
        window_size=window_size,
        drop=drop,
        attn_drop=attn_drop,
        name="enc3"
    )
    d3 = PatchMerging(out_dim=embed_dim * 8, name="down3")(x3)

    # Bottleneck
    xb = swin_stage(
        d3,
        dim=embed_dim * 8,
        depth=depths[3],
        num_heads=num_heads[3],
        window_size=window_size,
        drop=drop,
        attn_drop=attn_drop,
        name="bottleneck"
    )

    # Decoder
    u3 = PatchExpanding(out_dim=embed_dim * 4, name="up3")(xb)
    u3 = layers.Concatenate(name="skip3")([u3, x3])
    u3 = layers.Conv2D(embed_dim * 4, 1, padding="same", name="fuse3")(u3)
    u3 = swin_stage(
        u3,
        dim=embed_dim * 4,
        depth=depths[2],
        num_heads=num_heads[2],
        window_size=window_size,
        drop=drop,
        attn_drop=attn_drop,
        name="dec3"
    )

    u2 = PatchExpanding(out_dim=embed_dim * 2, name="up2")(u3)
    u2 = layers.Concatenate(name="skip2")([u2, x2])
    u2 = layers.Conv2D(embed_dim * 2, 1, padding="same", name="fuse2")(u2)
    u2 = swin_stage(
        u2,
        dim=embed_dim * 2,
        depth=depths[1],
        num_heads=num_heads[1],
        window_size=window_size,
        drop=drop,
        attn_drop=attn_drop,
        name="dec2"
    )

    u1 = PatchExpanding(out_dim=embed_dim, name="up1")(u2)
    u1 = layers.Concatenate(name="skip1")([u1, x1])
    u1 = layers.Conv2D(embed_dim, 1, padding="same", name="fuse1")(u1)
    u1 = swin_stage(
        u1,
        dim=embed_dim,
        depth=depths[0],
        num_heads=num_heads[0],
        window_size=window_size,
        drop=drop,
        attn_drop=attn_drop,
        name="dec1"
    )

    # Restore to original resolution
    out = layers.UpSampling2D(
        size=(patch_size, patch_size),
        interpolation="bilinear",
        name="final_up"
    )(u1)

    # Keep the output in float32 for numerical stability,
    # especially when mixed precision is enabled.
    if num_classes == 1:
        outputs = layers.Conv2D(
            1,
            1,
            activation="sigmoid",
            dtype="float32",
            name="seg_head"
        )(out)
    else:
        outputs = layers.Conv2D(
            num_classes,
            1,
            activation="softmax",
            dtype="float32",
            name="seg_head"
        )(out)

    return Model(inputs, outputs, name="SwinUNet_WindowAttention")