import tensorflow as tf
from tensorflow.keras import layers, Model

def _conv_bn_relu(x, filters, k=3, s=1, d=1, name=None):
    x = layers.Conv2D(filters, k, strides=s, dilation_rate=d, padding="same",
                      use_bias=False, kernel_initializer="he_normal",
                      name=None if name is None else f"{name}_conv")(x)
    x = layers.BatchNormalization(name=None if name is None else f"{name}_bn")(x)
    x = layers.Activation("relu", name=None if name is None else f"{name}_relu")(x)
    return x

def _separable_conv_bn_relu(x, filters, k=3, s=1, d=1, name=None):
    # depthwise + pointwise (SeparableConv2D)
    x = layers.SeparableConv2D(filters, k, strides=s, dilation_rate=d, padding="same",
                               use_bias=False, depthwise_initializer="he_normal",
                               pointwise_initializer="he_normal",
                               name=None if name is None else f"{name}_sepconv")(x)
    x = layers.BatchNormalization(name=None if name is None else f"{name}_bn")(x)
    x = layers.Activation("relu", name=None if name is None else f"{name}_relu")(x)
    return x

def _make_aspp(x, filters=256, atrous_rates=(6, 12, 18), name="aspp"):
    # 1x1
    b0 = _conv_bn_relu(x, filters, k=1, name=f"{name}_b0")

    # atrous conv branches
    b1 = _conv_bn_relu(x, filters, k=3, d=atrous_rates[0], name=f"{name}_b1")
    b2 = _conv_bn_relu(x, filters, k=3, d=atrous_rates[1], name=f"{name}_b2")
    b3 = _conv_bn_relu(x, filters, k=3, d=atrous_rates[2], name=f"{name}_b3")

    # image pooling branch
    pool = layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    pool = layers.Reshape((1, 1, tf.keras.backend.int_shape(x)[-1]), name=f"{name}_reshape")(pool)
    pool = _conv_bn_relu(pool, filters, k=1, name=f"{name}_poolproj")

    # upsample pooled feature to x spatial size
    def _resize_like(t):
        feat, ref = t
        ref_shape = tf.shape(ref)
        return tf.image.resize(feat, (ref_shape[1], ref_shape[2]), method="bilinear")

    pool = layers.Lambda(_resize_like, name=f"{name}_pool_up")([pool, x])

    # concat + projection
    y = layers.Concatenate(name=f"{name}_concat")([b0, b1, b2, b3, pool])
    y = _conv_bn_relu(y, filters, k=1, name=f"{name}_proj")
    y = layers.Dropout(0.1, name=f"{name}_drop")(y)
    return y

def _resnet50_backbone(inputs, output_stride=16, name="resnet50"):
    """
    Returns:
      high_level: feature map from C5 (or stride depending on output_stride)
      low_level : feature map from C2 (stride 4) for decoder skip
    """
    if output_stride not in (8, 16):
        raise ValueError("output_stride must be 8 or 16")

    # We build ResNet50 manually to control output_stride via stride/dilation in conv4/conv5 blocks.
    # For simplicity + reliability, we leverage keras ResNet50 and tap intermediate layers,
    # then optionally adjust dilation on later blocks is non-trivial. So we do a pragmatic approach:
    # - Use keras ResNet50 as-is (OS=32), then add dilated conv to approximate OS=16/8 behavior.
    # If you need strict OS control (paper-faithful), tell me and I'll provide a full dilated ResNet implementation.

    base = tf.keras.applications.ResNet50(
        include_top=False, weights=None, input_tensor=inputs
    )

    # Low-level feature: conv2_block3_out (stride 4)
    low_level = base.get_layer("conv2_block3_out").output

    # High-level feature: conv4_block6_out (stride 16) is a good choice for OS=16-like
    # If output_stride=8, we can take conv3_block4_out (stride 8) as high-level, but ASPP rates should change.
    if output_stride == 16:
        high_level = base.get_layer("conv4_block6_out").output  # stride 16
    else:
        high_level = base.get_layer("conv3_block4_out").output  # stride 8

    return high_level, low_level

def DeepLabV3Plus(
    input_shape=(128, 128, 1),
    num_classes=1,
    output_stride=16,
    aspp_filters=256,
    aspp_rates=None,
    decoder_filters=256,
    low_level_filters=48,
    dropout=0.1,
    use_separable_decoder=True,
    final_activation=None,
):
    """
    DeepLabV3+ (framework) in TF-Keras.
    - Backbone: ResNet50 (weights=None by default)
    - ASPP + decoder with low-level skip.
    - Works for binary (num_classes=1) or multi-class (num_classes>1).

    Notes:
    - If your input is grayscale, ResNet expects 3 channels normally. Here we project to 3ch with a 1x1 conv.
    """
    if aspp_rates is None:
        # Typical rates for OS=16: (6,12,18), for OS=8: (12,24,36)
        aspp_rates = (6, 12, 18) if output_stride == 16 else (12, 24, 36)

    if final_activation is None:
        final_activation = "sigmoid" if num_classes == 1 else "softmax"

    inputs = layers.Input(shape=input_shape, name="input")

    # If grayscale, project to 3 channels for ResNet
    x = inputs
    if input_shape[-1] != 3:
        x = layers.Conv2D(3, 1, padding="same", use_bias=False, name="gray_to_rgb")(x)
        x = layers.BatchNormalization(name="gray_to_rgb_bn")(x)
        x = layers.Activation("relu", name="gray_to_rgb_relu")(x)

    high, low = _resnet50_backbone(x, output_stride=output_stride)

    # ASPP
    aspp = _make_aspp(high, filters=aspp_filters, atrous_rates=aspp_rates, name="aspp")

    # Upsample ASPP to low-level spatial size
    def _resize_to_low(t):
        feat, ref = t
        ref_shape = tf.shape(ref)
        return tf.image.resize(feat, (ref_shape[1], ref_shape[2]), method="bilinear")

    aspp_up = layers.Lambda(_resize_to_low, name="aspp_up")([aspp, low])

    # Low-level projection
    low_proj = _conv_bn_relu(low, low_level_filters, k=1, name="low_proj")

    # Decoder concat
    dec = layers.Concatenate(name="decoder_concat")([aspp_up, low_proj])

    # Decoder refinement
    if use_separable_decoder:
        dec = _separable_conv_bn_relu(dec, decoder_filters, k=3, name="decoder_1")
        dec = _separable_conv_bn_relu(dec, decoder_filters, k=3, name="decoder_2")
    else:
        dec = _conv_bn_relu(dec, decoder_filters, k=3, name="decoder_1")
        dec = _conv_bn_relu(dec, decoder_filters, k=3, name="decoder_2")

    dec = layers.Dropout(dropout, name="decoder_drop")(dec)

    # Upsample to input resolution
    def _resize_to_input(t):
        feat, ref = t
        ref_shape = tf.shape(ref)
        return tf.image.resize(feat, (ref_shape[1], ref_shape[2]), method="bilinear")

    dec_up = layers.Lambda(_resize_to_input, name="decoder_up")([dec, inputs])

    # Logits
    logits = layers.Conv2D(num_classes, 1, padding="same", name="logits")(dec_up)

    # Output
    outputs = layers.Activation(final_activation, name="pred")(logits)

    return Model(inputs=inputs, outputs=outputs, name="DeepLabV3Plus")

