import tensorflow as tf
from tensorflow.keras import layers, Model
import gc

# ============================================
# 1. OPTIMIZED UTILITY FUNCTIONS
# ============================================

def _conv_bn_relu(x, filters, k=3, s=1, d=1, name=None):
    """Optimized Conv + BN + ReLU with memory efficiency"""
    x = layers.Conv2D(filters, k, strides=s, dilation_rate=d, padding="same",
                      use_bias=False, 
                      kernel_initializer="he_normal",
                      name=None if name is None else f"{name}_conv")(x)
    x = layers.BatchNormalization(name=None if name is None else f"{name}_bn")(x)
    x = layers.Activation("relu", name=None if name is None else f"{name}_relu")(x)
    return x

def _separable_conv_bn_relu(x, filters, k=3, s=1, d=1, name=None):
    """Memory efficient separable convolution"""
    x = layers.SeparableConv2D(filters, k, strides=s, dilation_rate=d, padding="same",
                               use_bias=False,
                               depthwise_initializer="he_normal",
                               pointwise_initializer="he_normal",
                               name=None if name is None else f"{name}_sepconv")(x)
    x = layers.BatchNormalization(name=None if name is None else f"{name}_bn")(x)
    x = layers.Activation("relu", name=None if name is None else f"{name}_relu")(x)
    return x

# ============================================
# 2. OPTIMIZED ASPP MODULE (REDUCED MEMORY)
# ============================================

def _make_aspp(x, filters=128, atrous_rates=(6, 12, 18), name="aspp"):
    """
    Optimized ASPP with fewer branches and memory efficiency
    """
    # Get input channels
    input_channels = tf.keras.backend.int_shape(x)[-1]
    
    # 1x1 convolution branch
    b0 = _conv_bn_relu(x, filters, k=1, name=f"{name}_b0")
    
    # Atrous conv branches (reduced from 3 to 2 for memory efficiency)
    b1 = _conv_bn_relu(x, filters, k=3, d=atrous_rates[0], name=f"{name}_b1")
    b2 = _conv_bn_relu(x, filters, k=3, d=atrous_rates[1], name=f"{name}_b2")
    # Optional third branch (uncomment if memory permits)
    # b3 = _conv_bn_relu(x, filters, k=3, d=atrous_rates[2], name=f"{name}_b3")
    
    # Image pooling branch
    pool = layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    pool = layers.Reshape((1, 1, input_channels), name=f"{name}_reshape")(pool)
    pool = _conv_bn_relu(pool, filters, k=1, name=f"{name}_poolproj")
    
    # Upsample pooled feature
    pool = tf.image.resize(pool, tf.shape(x)[1:3], method="bilinear")
    
    # Concatenate and project
    y = layers.Concatenate(name=f"{name}_concat")([b0, b1, b2, pool])  # Removed b3
    y = _conv_bn_relu(y, filters, k=1, name=f"{name}_proj")
    y = layers.Dropout(0.1, name=f"{name}_drop")(y)
    
    return y

# ============================================
# 3. LIGHTWEIGHT BACKBONE (MOBILENETV2)
# ============================================

def _lightweight_backbone(inputs, output_stride=16, backbone_type="mobilenetv2"):
    """
    Memory efficient backbone instead of ResNet50
    """
    if backbone_type == "mobilenetv2":
        from tensorflow.keras.applications import MobileNetV2
        
        # Use smaller alpha for fewer parameters
        base = MobileNetV2(
            include_top=False,
            weights=None,
            input_tensor=inputs,
            alpha=0.5  # Reduce channels by 50%
        )
        
        # Low-level feature (stride 4) - early layer
        low_level = base.get_layer("block_1_expand_relu").output
        
        # High-level feature based on output_stride
        if output_stride == 16:
            high_level = base.get_layer("block_13_expand_relu").output
        else:  # output_stride == 8
            high_level = base.get_layer("block_6_expand_relu").output
            
    elif backbone_type == "efficientnetb0":
        from tensorflow.keras.applications import EfficientNetB0
        
        base = EfficientNetB0(
            include_top=False,
            weights=None,
            input_tensor=inputs
        )
        
        low_level = base.get_layer("block2a_expand_activation").output
        high_level = base.get_layer("block6a_expand_activation").output
        
    else:  # Tiny custom backbone
        # Extremely lightweight custom backbone
        x = _conv_bn_relu(inputs, 16, k=3, s=2, name="backbone_stem")
        x = _separable_conv_bn_relu(x, 32, k=3, s=2, name="backbone_block1")
        low_level = x  # stride 4
        
        x = _separable_conv_bn_relu(x, 64, k=3, s=2, name="backbone_block2")
        x = _separable_conv_bn_relu(x, 128, k=3, s=2, name="backbone_block3")
        high_level = x  # stride 16 if we have 2 more blocks
        
        return high_level, low_level
    
    return high_level, low_level

# ============================================
# 4. OPTIMIZED DEEPLABV3+ ARCHITECTURE
# ============================================

def DeepLabV3Plus(
    input_shape=(128, 128, 1),
    num_classes=1,
    output_stride=16,  # 16 lebih hemat memori dari 8
    aspp_filters=64,   # Optimal untuk memory (bukan 8 atau 256)
    aspp_rates=None,
    decoder_filters=48,
    low_level_filters=24,
    dropout=0.1,
    use_separable_decoder=True,
    backbone_type="mobilenetv2",  # mobilenetv2, efficientnetb0, or custom
    final_activation=None,
):
    """
    Memory-Efficient DeepLabV3+ Implementation
    
    Args:
        backbone_type: 'mobilenetv2' (default), 'efficientnetb0', or 'custom'
    """
    
    # Set ASPP rates based on output_stride
    if aspp_rates is None:
        aspp_rates = (6, 12) if output_stride == 16 else (12, 24)  # Only 2 rates for memory
    
    # Set final activation
    if final_activation is None:
        final_activation = "sigmoid" if num_classes == 1 else "softmax"
    
    # Input layer
    inputs = layers.Input(shape=input_shape, name="input")
    
    # Handle grayscale input (1 channel -> 3 channels)
    x = inputs
    if input_shape[-1] != 3:
        x = layers.Conv2D(3, 1, padding="same", use_bias=False, 
                         name="gray_to_rgb")(x)
        x = layers.BatchNormalization(name="gray_to_rgb_bn")(x)
        x = layers.Activation("relu", name="gray_to_rgb_relu")(x)
    
    # Backbone
    with tf.name_scope("backbone"):
        high_level, low_level = _lightweight_backbone(
            x, output_stride=output_stride, backbone_type=backbone_type
        )
    
    # ASPP Module
    with tf.name_scope("aspp"):
        aspp = _make_aspp(high_level, filters=aspp_filters, 
                         atrous_rates=aspp_rates, name="aspp")
    
    # Upsample ASPP to low-level feature size
    aspp_up = tf.image.resize(aspp, tf.shape(low_level)[1:3], method="bilinear")
    
    # Low-level feature projection
    with tf.name_scope("low_level_projection"):
        low_proj = _conv_bn_relu(low_level, low_level_filters, k=1, name="low_proj")
    
    # Decoder concatenation
    with tf.name_scope("decoder"):
        dec = layers.Concatenate(name="decoder_concat")([aspp_up, low_proj])
        
        # Decoder refinement
        if use_separable_decoder:
            dec = _separable_conv_bn_relu(dec, decoder_filters, k=3, name="decoder_1")
            dec = _separable_conv_bn_relu(dec, decoder_filters, k=3, name="decoder_2")
        else:
            dec = _conv_bn_relu(dec, decoder_filters, k=3, name="decoder_1")
            dec = _conv_bn_relu(dec, decoder_filters, k=3, name="decoder_2")
        
        dec = layers.Dropout(dropout, name="decoder_drop")(dec)
    
    # Final upsampling to input resolution
    final_up = tf.image.resize(dec, tf.shape(inputs)[1:3], method="bilinear")
    
    # Output layer
    logits = layers.Conv2D(num_classes, 1, padding="same", name="logits")(final_up)
    outputs = layers.Activation(final_activation, name="prediction")(logits)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name=f"DeepLabV3Plus_{backbone_type}")
    
    return model

# ============================================
# 5. MEMORY OPTIMIZATION SETUP
# ============================================

def setup_memory_optimization(gpu_memory_limit_mb=4096):
    """Configure GPU memory settings"""
    
    # Clear previous session
    tf.keras.backend.clear_session()
    gc.collect()
    
    # Get GPUs
    gpus = tf.config.experimental.list_physical_devices('GPU')
    
    if gpus:
        try:
            for gpu in gpus:
                # Enable memory growth
                tf.config.experimental.set_memory_growth(gpu, True)
                
                # Optional: Set memory limit
                tf.config.experimental.set_virtual_device_configuration(
                    gpu,
                    [tf.config.experimental.VirtualDeviceConfiguration(
                        memory_limit=gpu_memory_limit_mb
                    )]
                )
            print(f"✅ Configured {len(gpus)} GPU(s) with memory optimization")
        except RuntimeError as e:
            print(f"⚠️ GPU configuration error: {e}")
    else:
        print("⚠️ No GPU found, using CPU")
    
    # Enable mixed precision (optional, for compatible GPUs)
    try:
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        print("✅ Mixed precision enabled")
    except:
        print("⚠️ Mixed precision not available")

# ============================================
# 6. MODEL COMPILATION WITH MEMORY EFFICIENCY
# ============================================

# def create_and_compile_model(
#     input_shape=(128, 128, 1),
#     num_classes=1,
#     learning_rate=1e-4,
#     batch_size=4  # Small batch size for memory efficiency
# ):
#     """Create, optimize and compile the model"""
    
#     # Setup memory optimization
#     setup_memory_optimization(gpu_memory_limit_mb=4096)
    
#     # Create model with memory-efficient configuration
#     model = DeepLabV3Plus(
#         input_shape=input_shape,
#         num_classes=num_classes,
#         output_stride=16,           # More memory efficient than 8
#         aspp_filters=64,            # Optimal for 128x128
#         decoder_filters=48,
#         low_level_filters=24,
#         dropout=0.1,
#         use_separable_decoder=True,  # More efficient
#         backbone_type="mobilenetv2"  # Lightweight backbone
#     )
    
#     # Compile with memory-efficient settings
#     optimizer = tf.keras.optimizers.Adam(
#         learning_rate=learning_rate,
#         beta_1=0.9,
#         beta_2=0.999,
#         epsilon=1e-07
#     )
    
#     # Loss function
#     if num_classes == 1:
#         loss = tf.keras.losses.BinaryCrossentropy(from_logits=False)
#     else:
#         loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    
#     model.compile(
#         optimizer=optimizer,
#         loss=loss,
#         metrics=['accuracy', 'iou_score'] if num_classes == 1 else ['accuracy']
#     )
    
#     # Print model summary
#     model.summary()
    
#     # Calculate memory usage
#     total_params = model.count_params()
#     trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
#     print(f"\n📊 Model Statistics:")
#     print(f"   Total parameters: {total_params:,}")
#     print(f"   Trainable parameters: {trainable_params:,}")
#     print(f"   Estimated memory: ~{(total_params * 4) / (1024**2):.2f} MB (float32)")
    
#     return model

# # ============================================
# # 7. USAGE EXAMPLE
# # ============================================

# if __name__ == "__main__":
    
#     # Create model with memory optimization
#     model = create_and_compile_model(
#         input_shape=(128, 128, 1),
#         num_classes=1,
#         learning_rate=1e-4
#     )
    
#     # Test with dummy data
#     dummy_input = tf.random.normal((2, 128, 128, 1))  # Batch size 2
#     dummy_output = model(dummy_input, training=False)
    
#     print(f"\n✅ Model test successful!")
#     print(f"   Input shape: {dummy_input.shape}")
#     print(f"   Output shape: {dummy_output.shape}")
    
#     # Display architecture diagram
#     tf.keras.utils.plot_model(
#         model, 
#         to_file='deeplabv3plus_architecture.png', 
#         show_shapes=True, 
#         show_dtype=True,
#         dpi=96
#     )
#     print("\n📁 Architecture diagram saved as 'deeplabv3plus_architecture.png'")