import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, filters, n_convs=2, use_bn=True, name="cb"):
    """
    Standard convolutional block:
    Conv2D -> BN (optional) -> ReLU

    Args:
        x: input tensor
        filters: number of filters
        n_convs: number of conv layers in this block
        use_bn: whether to use BatchNormalization
        name: base name for layers
    """
    for i in range(n_convs):
        x = layers.Conv2D(
            filters,
            kernel_size=3,
            padding="same",
            use_bias=not use_bn,
            kernel_initializer="he_normal",
            name=f"{name}_conv{i+1}"
        )(x)

        if use_bn:
            x = layers.BatchNormalization(name=f"{name}_bn{i+1}")(x)

        x = layers.Activation("relu", name=f"{name}_relu{i+1}")(x)

    return x


def upsample_project_block(x, filters, use_bn=True, name="up"):
    """
    Upsample feature map and project channels before concatenation.

    Args:
        x: input tensor
        filters: target number of filters
        use_bn: whether to use BatchNormalization
        name: base layer name
    """
    x = layers.UpSampling2D(
        size=(2, 2),
        interpolation="bilinear",
        name=f"{name}_upsample"
    )(x)

    x = layers.Conv2D(
        filters,
        kernel_size=1,
        padding="same",
        use_bias=not use_bn,
        kernel_initializer="he_normal",
        name=f"{name}_proj_conv"
    )(x)

    if use_bn:
        x = layers.BatchNormalization(name=f"{name}_proj_bn")(x)

    x = layers.Activation("relu", name=f"{name}_proj_relu")(x)
    return x


def build_unetpp_2d(
    input_shape=(128, 128, 1),
    num_classes=1,
    output_activation="sigmoid",
    base_filters=32,
    depth=2,
    encoder_n_convs=2,
    decoder_n_convs=1,
    use_bn=True,
    deep_supervision=False,
):
    """
    Revised UNet++ (Nested U-Net) 2D implementation.

    Key revisions:
    1. Uses UpSampling2D + 1x1 projection instead of tf.image.resize custom layer
    2. Keeps encoder blocks richer and nested decoder blocks lighter
    3. Supports optional deep supervision
    4. Final prediction can fuse multiple top decoder nodes

    Args:
        input_shape: input image shape (H, W, C)
        num_classes: number of output channels/classes
        output_activation: output activation, e.g. "sigmoid"
        base_filters: base number of filters
        depth: nesting depth; depth=2 means 3 resolution levels
        encoder_n_convs: number of convs in encoder/bottleneck blocks
        decoder_n_convs: number of convs in nested decoder blocks
        use_bn: whether to use BatchNormalization
        deep_supervision: whether to return averaged deep supervision output

    Returns:
        Keras Model
    """

    inputs = layers.Input(shape=input_shape, name="input")

    # filters per level
    filters = [base_filters * (2 ** i) for i in range(depth + 1)]

    # nested nodes: X[i][j]
    # i = resolution level
    # j = nested depth
    X = [[None for _ in range(depth + 1)] for __ in range(depth + 1)]

    # =========================
    # Encoder backbone: X[i][0]
    # =========================
    x = inputs
    for i in range(depth):
        X[i][0] = conv_block(
            x,
            filters=filters[i],
            n_convs=encoder_n_convs,
            use_bn=use_bn,
            name=f"enc_{i}_0"
        )
        x = layers.MaxPooling2D(pool_size=2, name=f"pool_{i}")(X[i][0])

    # Bottleneck
    X[depth][0] = conv_block(
        x,
        filters=filters[depth],
        n_convs=encoder_n_convs,
        use_bn=use_bn,
        name=f"enc_{depth}_0"
    )

    # =========================
    # Nested decoder pathways
    # =========================
    for j in range(1, depth + 1):
        for i in range(0, depth - j + 1):
            concat_list = []

            # previous nodes at same resolution
            for k in range(j):
                concat_list.append(X[i][k])

            # upsample from lower resolution node
            up = upsample_project_block(
                X[i + 1][j - 1],
                filters=filters[i],
                use_bn=use_bn,
                name=f"up_{i}_{j}"
            )
            concat_list.append(up)

            x_ij = layers.Concatenate(name=f"concat_{i}_{j}")(concat_list)

            X[i][j] = conv_block(
                x_ij,
                filters=filters[i],
                n_convs=decoder_n_convs,
                use_bn=use_bn,
                name=f"nested_{i}_{j}"
            )

    # =========================
    # Output heads
    # =========================
    if deep_supervision:
        # build output from X[0][1] ... X[0][depth]
        outputs_list = []
        for j in range(1, depth + 1):
            out = layers.Conv2D(
                num_classes,
                kernel_size=1,
                padding="same",
                kernel_initializer="he_normal",
                name=f"seg_head_{j}"
            )(X[0][j])

            if output_activation:
                out = layers.Activation(output_activation, name=f"activation_{j}")(out)

            outputs_list.append(out)

        # average all outputs into one final output
        if len(outputs_list) > 1:
            final_output = layers.Average(name="final_output")(outputs_list)
        else:
            final_output = outputs_list[0]

        model = Model(inputs, final_output, name="UNetPP2D_DeepSup")

    else:
        # Fuse all top-row decoder nodes for stronger final representation
        top_nodes = [X[0][j] for j in range(1, depth + 1)]

        if len(top_nodes) == 1:
            final = top_nodes[0]
        else:
            final = layers.Concatenate(name="final_concat")(top_nodes)
            final = conv_block(
                final,
                filters=filters[0],
                n_convs=1,
                use_bn=use_bn,
                name="final_fuse"
            )

        final_output = layers.Conv2D(
            num_classes,
            kernel_size=1,
            padding="same",
            kernel_initializer="he_normal",
            name="seg_head"
        )(final)

        if output_activation:
            final_output = layers.Activation(output_activation, name="activation")(final_output)

        model = Model(inputs, final_output, name="UNetPP2D")

    return model