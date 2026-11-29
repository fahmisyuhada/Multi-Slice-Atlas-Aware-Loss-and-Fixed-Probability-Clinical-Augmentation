import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, UpSampling2D, Dropout,
    Activation, Add, Multiply, Concatenate, BatchNormalization, Layer
)
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# EDGE DETECTION LAYER (FIXED - Supports multi-channel)
# ============================================================================

class SobelEdgeDetection(Layer):
    """
    Sobel edge detection as a proper Keras layer
    Fixed to handle multi-channel inputs
    """
    def __init__(self, reduce_channels=True, boost_factor=0.15, **kwargs):
        super().__init__(**kwargs)
        self.reduce_channels = reduce_channels
        self.boost_factor = boost_factor
        
    def build(self, input_shape):
        # Define Sobel kernels as constants
        sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
        sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
        
        # Reshape to proper convolution kernel shape [height, width, in_channels, out_channels]
        # Use depthwise convolution approach: separate kernel per input channel
        self.sobel_x = tf.reshape(sobel_x, [3, 3, 1, 1])
        self.sobel_y = tf.reshape(sobel_y, [3, 3, 1, 1])
        
        # Optional: channel reduction conv to reduce computation
        if self.reduce_channels and input_shape[-1] > 1:
            self.reduce_conv = Conv2D(1, 1, padding='same', use_bias=False, name='edge_reduce')
        else:
            self.reduce_conv = None
            
        super().build(input_shape)
        
    def call(self, x):
        # Cast to float32 for edge detection
        x_f32 = tf.cast(x, tf.float32)
        
        # Reduce channels if needed (take mean or use 1x1 conv)
        if self.reduce_conv is not None and x_f32.shape[-1] > 1:
            x_f32 = self.reduce_conv(x_f32)
        elif x_f32.shape[-1] > 1:
            # Simple mean reduction across channels
            x_f32 = tf.reduce_mean(x_f32, axis=-1, keepdims=True)
        
        # Apply Sobel convolution using depthwise_conv2d
        # This handles single-channel input correctly
        edges_x = tf.nn.depthwise_conv2d(
            x_f32, self.sobel_x, 
            strides=[1, 1, 1, 1], 
            padding='SAME',
            data_format='NHWC'
        )
        edges_y = tf.nn.depthwise_conv2d(
            x_f32, self.sobel_y, 
            strides=[1, 1, 1, 1], 
            padding='SAME',
            data_format='NHWC'
        )
        
        # Magnitude
        edges = tf.sqrt(edges_x**2 + edges_y**2 + 1e-7)
        
        # Normalize to [0, 1] range
        edges = tf.clip_by_value(edges, 0.0, 1.0)
        
        # Cast back to input dtype
        edges = tf.cast(edges, x.dtype)
        
        return edges
    
    def compute_output_shape(self, input_shape):
        if self.reduce_conv is not None:
            return (input_shape[0], input_shape[1], input_shape[2], 1)
        else:
            return (input_shape[0], input_shape[1], input_shape[2], 1)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'reduce_channels': self.reduce_channels,
            'boost_factor': self.boost_factor
        })
        return config


class AttentionGateWithEdge(Layer):
    """
    Attention gate with edge awareness as a proper Keras Layer
    """
    def __init__(self, inter_channels, ker_init="he_normal", edge_boost=0.15, **kwargs):
        super().__init__(**kwargs)
        self.inter_channels = inter_channels
        self.ker_init = ker_init
        self.edge_boost = edge_boost
        
    def build(self, input_shape):
        # Convolution layers
        self.theta_x = Conv2D(self.inter_channels, 1, padding="same", kernel_initializer=self.ker_init)
        self.phi_g = Conv2D(self.inter_channels, 1, padding="same", kernel_initializer=self.ker_init)
        self.psi = Conv2D(1, 1, padding="same", kernel_initializer=self.ker_init)
        
        # Edge detection layer
        self.edge_detector = SobelEdgeDetection(reduce_channels=True, boost_factor=self.edge_boost)
        
        super().build(input_shape)
        
    def call(self, inputs):
        x, g = inputs
        
        # Standard attention
        theta_x = self.theta_x(x)
        phi_g = self.phi_g(g)
        
        add = tf.add(theta_x, phi_g)
        add = tf.nn.relu(add)
        
        psi = self.psi(add)
        psi = tf.nn.sigmoid(psi)
        
        # Edge detection on skip connection (output is [B, H, W, 1])
        edges = self.edge_detector(x)
        
        # Boost attention at edge locations
        # edges shape: [B, H, W, 1], psi shape: [B, H, W, 1]
        psi_edge = psi + self.edge_boost * edges
        psi_edge = tf.clip_by_value(psi_edge, 0.0, 1.0)
        
        # Apply attention
        out = tf.multiply(x, psi_edge)
        
        return out
    
    def compute_output_shape(self, input_shape):
        # Output shape same as input x shape
        return input_shape[0]
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'inter_channels': self.inter_channels,
            'ker_init': self.ker_init,
            'edge_boost': self.edge_boost
        })
        return config


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

def dice_coef(y_true, y_pred, smooth=1e-7):
    """Dice coefficient for evaluation"""
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def iou_metric(y_true, y_pred, smooth=1e-7):
    """Intersection over Union metric"""
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return (intersection + smooth) / (union + smooth)


def bce_tversky_loss(y_true, y_pred, alpha=0.3, beta=0.7, smooth=1e-7, bce_weight=0.5, tversky_weight=0.5):
    """
    Combined BCE + Tversky loss - Proven to work well (dice 0.8+)
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
    
    # BCE loss
    bce = K.binary_crossentropy(y_true, y_pred)
    bce = K.mean(bce)
    
    # Tversky loss
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    
    tp = K.sum(y_true_f * y_pred_f)
    fp = K.sum((1 - y_true_f) * y_pred_f)
    fn = K.sum(y_true_f * (1 - y_pred_f))
    
    tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
    tversky_loss = 1 - tversky
    
    # Combined loss
    total_loss = bce_weight * bce + tversky_weight * tversky_loss
    
    return total_loss


def edge_aware_loss(y_true, y_pred, edge_weight=0.3):
    """
    Edge-aware loss component to improve boundary quality
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Sobel kernels
    sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
    sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
    
    sobel_x = tf.reshape(sobel_x, [3, 3, 1, 1])
    sobel_y = tf.reshape(sobel_y, [3, 3, 1, 1])
    
    # Reduce to single channel for edge detection
    y_true_gray = tf.reduce_mean(y_true, axis=-1, keepdims=True)
    y_pred_gray = tf.reduce_mean(y_pred, axis=-1, keepdims=True)
    
    # Compute edges
    edges_true_x = tf.nn.conv2d(y_true_gray, sobel_x, strides=[1, 1, 1, 1], padding='SAME')
    edges_true_y = tf.nn.conv2d(y_true_gray, sobel_y, strides=[1, 1, 1, 1], padding='SAME')
    edges_true = tf.sqrt(edges_true_x**2 + edges_true_y**2 + 1e-7)
    
    edges_pred_x = tf.nn.conv2d(y_pred_gray, sobel_x, strides=[1, 1, 1, 1], padding='SAME')
    edges_pred_y = tf.nn.conv2d(y_pred_gray, sobel_y, strides=[1, 1, 1, 1], padding='SAME')
    edges_pred = tf.sqrt(edges_pred_x**2 + edges_pred_y**2 + 1e-7)
    
    # Mean absolute error on edges
    edge_loss = tf.reduce_mean(tf.abs(edges_true - edges_pred))
    
    return edge_loss * edge_weight


def combined_loss_with_edge(y_true, y_pred, alpha=0.3, beta=0.7, edge_weight=0.2):
    """
    Combined BCE + Tversky + Edge-aware loss
    """
    seg_loss = bce_tversky_loss(y_true, y_pred, alpha=alpha, beta=beta)
    edge_loss_val = edge_aware_loss(y_true, y_pred, edge_weight=edge_weight)
    
    return seg_loss + edge_loss_val


# ============================================================================
# CORE LAYERS
# ============================================================================

def conv_block(x, filters, dropout_rate=0.0, use_bn=False, ker_init="he_normal"):
    """Standard convolution block"""
    x = Conv2D(filters, 3, padding="same", kernel_initializer=ker_init)(x)
    if use_bn:
        x = BatchNormalization()(x)
    x = Activation("relu")(x)
    
    if dropout_rate > 0:
        x = Dropout(dropout_rate)(x)
    
    x = Conv2D(filters, 3, padding="same", kernel_initializer=ker_init)(x)
    if use_bn:
        x = BatchNormalization()(x)
    x = Activation("relu")(x)
    
    return x


def attention_gate(x, g, inter_channels, ker_init="he_normal"):
    """
    Standard attention gate
    """
    theta_x = Conv2D(inter_channels, 1, padding="same", kernel_initializer=ker_init)(x)
    phi_g = Conv2D(inter_channels, 1, padding="same", kernel_initializer=ker_init)(g)
    
    add = Add()([theta_x, phi_g])
    add = Activation("relu")(add)
    
    psi = Conv2D(1, 1, padding="same", kernel_initializer=ker_init)(add)
    psi = Activation("sigmoid")(psi)
    
    out = Multiply()([x, psi])
    return out


# ============================================================================
# MAIN MODELS
# ============================================================================

def Attention_UNET_2D(
    input_shape=(128, 128, 1),
    dropout=0.2,
    pos_prior=0.001,
    use_edge_attention=False,
    ker_init="he_normal"
):
    """
    Standard Attention UNET - Base model
    """
    inputs = Input(shape=input_shape)
    
    # Encoder
    c1 = conv_block(inputs, 32, dropout_rate=dropout, ker_init=ker_init)
    p1 = MaxPooling2D(pool_size=(2, 2))(c1)
    
    c2 = conv_block(p1, 64, dropout_rate=dropout, ker_init=ker_init)
    p2 = MaxPooling2D(pool_size=(2, 2))(c2)
    
    c3 = conv_block(p2, 128, dropout_rate=dropout, ker_init=ker_init)
    p3 = MaxPooling2D(pool_size=(2, 2))(c3)
    
    c4 = conv_block(p3, 256, dropout_rate=dropout, ker_init=ker_init)
    p4 = MaxPooling2D(pool_size=(2, 2))(c4)
    
    # Bottleneck
    bn = conv_block(p4, 512, dropout_rate=dropout, ker_init=ker_init)
    
    # Decoder level 4
    u4 = UpSampling2D(size=(2, 2))(bn)
    u4 = Conv2D(256, 2, padding="same", kernel_initializer=ker_init)(u4)
    u4 = Activation("relu")(u4)
    
    if use_edge_attention:
        att4 = AttentionGateWithEdge(inter_channels=max(1, 256 // 2), ker_init=ker_init)([c4, u4])
    else:
        att4 = attention_gate(c4, u4, inter_channels=max(1, 256 // 2), ker_init=ker_init)
    u4 = Concatenate(axis=-1)([u4, att4])
    d4 = conv_block(u4, 256, dropout_rate=dropout, ker_init=ker_init)
    
    # Decoder level 3
    u3 = UpSampling2D(size=(2, 2))(d4)
    u3 = Conv2D(128, 2, padding="same", kernel_initializer=ker_init)(u3)
    u3 = Activation("relu")(u3)
    
    if use_edge_attention:
        att3 = AttentionGateWithEdge(inter_channels=max(1, 128 // 2), ker_init=ker_init)([c3, u3])
    else:
        att3 = attention_gate(c3, u3, inter_channels=max(1, 128 // 2), ker_init=ker_init)
    u3 = Concatenate(axis=-1)([u3, att3])
    d3 = conv_block(u3, 128, dropout_rate=dropout, ker_init=ker_init)
    
    # Decoder level 2
    u2 = UpSampling2D(size=(2, 2))(d3)
    u2 = Conv2D(64, 2, padding="same", kernel_initializer=ker_init)(u2)
    u2 = Activation("relu")(u2)
    
    if use_edge_attention:
        att2 = AttentionGateWithEdge(inter_channels=max(1, 64 // 2), ker_init=ker_init)([c2, u2])
    else:
        att2 = attention_gate(c2, u2, inter_channels=max(1, 64 // 2), ker_init=ker_init)
    u2 = Concatenate(axis=-1)([u2, att2])
    d2 = conv_block(u2, 64, dropout_rate=dropout, ker_init=ker_init)
    
    # Decoder level 1
    u1 = UpSampling2D(size=(2, 2))(d2)
    u1 = Conv2D(32, 2, padding="same", kernel_initializer=ker_init)(u1)
    u1 = Activation("relu")(u1)
    
    if use_edge_attention:
        att1 = AttentionGateWithEdge(inter_channels=max(1, 32 // 2), ker_init=ker_init)([c1, u1])
    else:
        att1 = attention_gate(c1, u1, inter_channels=max(1, 32 // 2), ker_init=ker_init)
    u1 = Concatenate(axis=-1)([u1, att1])
    d1 = conv_block(u1, 32, dropout_rate=dropout, ker_init=ker_init)
    
    # Output layer
    pos_prior = float(pos_prior)
    pos_prior = min(max(pos_prior, 1e-7), 1.0 - 1e-7)
    prior_logit = np.log(pos_prior / (1.0 - pos_prior))
    
    outputs = Conv2D(
        1, 1,
        activation="sigmoid",
        bias_initializer=tf.keras.initializers.Constant(prior_logit),
        kernel_initializer=ker_init,
        padding="same",
        name="mask",
    )(d1)
    
    model = Model(inputs=inputs, outputs=outputs, name="Attention_UNET_2D")
    return model


def Enhanced_Attention_UNET(
    input_shape=(128, 128, 1),
    dropout=0.15,
    pos_prior=0.003,
    use_edge_attention=True,
    use_batch_norm=True,
    ker_init="he_normal"
):
    """
    Enhanced Attention UNET with improvements for under-segmentation and edges
    """
    inputs = Input(shape=input_shape)
    
    # Encoder with optional batch norm
    c1 = conv_block(inputs, 32, dropout_rate=dropout*0.5, use_bn=use_batch_norm, ker_init=ker_init)
    p1 = MaxPooling2D(pool_size=(2, 2))(c1)
    
    c2 = conv_block(p1, 64, dropout_rate=dropout, use_bn=use_batch_norm, ker_init=ker_init)
    p2 = MaxPooling2D(pool_size=(2, 2))(c2)
    
    c3 = conv_block(p2, 128, dropout_rate=dropout, use_bn=use_batch_norm, ker_init=ker_init)
    p3 = MaxPooling2D(pool_size=(2, 2))(c3)
    
    c4 = conv_block(p3, 256, dropout_rate=dropout, use_bn=use_batch_norm, ker_init=ker_init)
    p4 = MaxPooling2D(pool_size=(2, 2))(c4)
    
    # Bottleneck
    bn = conv_block(p4, 512, dropout_rate=dropout*1.2, use_bn=use_batch_norm, ker_init=ker_init)
    
    # Decoder level 4
    u4 = UpSampling2D(size=(2, 2))(bn)
    u4 = Conv2D(256, 2, padding="same", kernel_initializer=ker_init)(u4)
    u4 = Activation("relu")(u4)
    
    if use_edge_attention:
        att4 = AttentionGateWithEdge(inter_channels=max(1, 256 // 2), ker_init=ker_init)([c4, u4])
    else:
        att4 = attention_gate(c4, u4, inter_channels=max(1, 256 // 2), ker_init=ker_init)
    u4 = Concatenate(axis=-1)([u4, att4])
    d4 = conv_block(u4, 256, dropout_rate=dropout, use_bn=use_batch_norm, ker_init=ker_init)
    
    # Decoder level 3
    u3 = UpSampling2D(size=(2, 2))(d4)
    u3 = Conv2D(128, 2, padding="same", kernel_initializer=ker_init)(u3)
    u3 = Activation("relu")(u3)
    
    if use_edge_attention:
        att3 = AttentionGateWithEdge(inter_channels=max(1, 128 // 2), ker_init=ker_init)([c3, u3])
    else:
        att3 = attention_gate(c3, u3, inter_channels=max(1, 128 // 2), ker_init=ker_init)
    u3 = Concatenate(axis=-1)([u3, att3])
    d3 = conv_block(u3, 128, dropout_rate=dropout, use_bn=use_batch_norm, ker_init=ker_init)
    
    # Decoder level 2
    u2 = UpSampling2D(size=(2, 2))(d3)
    u2 = Conv2D(64, 2, padding="same", kernel_initializer=ker_init)(u2)
    u2 = Activation("relu")(u2)
    
    if use_edge_attention:
        att2 = AttentionGateWithEdge(inter_channels=max(1, 64 // 2), ker_init=ker_init)([c2, u2])
    else:
        att2 = attention_gate(c2, u2, inter_channels=max(1, 64 // 2), ker_init=ker_init)
    u2 = Concatenate(axis=-1)([u2, att2])
    d2 = conv_block(u2, 64, dropout_rate=dropout, use_bn=use_batch_norm, ker_init=ker_init)
    
    # Decoder level 1
    u1 = UpSampling2D(size=(2, 2))(d2)
    u1 = Conv2D(32, 2, padding="same", kernel_initializer=ker_init)(u1)
    u1 = Activation("relu")(u1)
    
    if use_edge_attention:
        att1 = AttentionGateWithEdge(inter_channels=max(1, 32 // 2), ker_init=ker_init)([c1, u1])
    else:
        att1 = attention_gate(c1, u1, inter_channels=max(1, 32 // 2), ker_init=ker_init)
    u1 = Concatenate(axis=-1)([u1, att1])
    d1 = conv_block(u1, 32, dropout_rate=dropout*0.5, use_bn=use_batch_norm, ker_init=ker_init)
    
    # Output layer
    pos_prior = float(pos_prior)
    pos_prior = min(max(pos_prior, 1e-7), 1.0 - 1e-7)
    prior_logit = np.log(pos_prior / (1.0 - pos_prior))
    
    outputs = Conv2D(
        1, 1,
        activation="sigmoid",
        bias_initializer=tf.keras.initializers.Constant(prior_logit),
        kernel_initializer=ker_init,
        padding="same",
        name="mask",
    )(d1)
    
    model = Model(inputs=inputs, outputs=outputs, name="Enhanced_Attention_UNET")
    return model


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def build_model(
    model_type='attention_unet',
    input_shape=(64, 64, 1),
    dropout=0.15,
    pos_prior=0.003,
    use_edge_attention=True,
    use_batch_norm=True
):
    """
    Factory function to build the desired model
    """
    if model_type == 'attention_unet':
        model = Attention_UNET_2D(
            input_shape=input_shape,
            dropout=dropout,
            pos_prior=pos_prior,
            use_edge_attention=use_edge_attention
        )
    elif model_type == 'enhanced_attention_unet':
        model = Enhanced_Attention_UNET(
            input_shape=input_shape,
            dropout=dropout,
            pos_prior=pos_prior,
            use_edge_attention=use_edge_attention,
            use_batch_norm=use_batch_norm
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    return model


# ============================================================================
# POST-PROCESSING
# ============================================================================

def post_process_prediction(pred_mask, threshold=0.5, min_area=100, smooth_sigma=0.5):
    """
    Post-process prediction to refine edges and remove small artifacts
    """
    try:
        from scipy import ndimage
        from skimage import morphology
        from scipy.ndimage import binary_fill_holes, gaussian_filter
    except ImportError:
        print("Warning: scipy/skimage not available, returning thresholded mask")
        return (pred_mask > threshold).astype(np.float32)
    
    # Ensure 2D
    if len(pred_mask.shape) == 3:
        pred_mask = pred_mask.squeeze()
    
    # Threshold
    binary = (pred_mask > threshold).astype(np.float32)
    
    # Morphological closing to fill small holes
    closed = morphology.binary_closing(binary, morphology.disk(2))
    
    # Remove small objects
    labeled, num_features = ndimage.label(closed)
    sizes = ndimage.sum(closed, labeled, range(num_features + 1))
    
    for i in range(1, num_features + 1):
        if sizes[i] < min_area:
            closed[labeled == i] = 0
    
    # Fill small holes
    closed = binary_fill_holes(closed)
    
    # Smooth edges
    smoothed = gaussian_filter(closed.astype(np.float32), sigma=smooth_sigma)
    
    return (smoothed > threshold).astype(np.float32)


# if __name__ == "__main__":
#     print("=" * 60)
#     print("ENHANCED ATTENTION UNET FOR MEDICAL IMAGE SEGMENTATION")
#     print("=" * 60)
    
#     # Build model
#     model = build_model(
#         model_type='enhanced_attention_unet',
#         input_shape=(64, 64, 1),
#         dropout=0.15,
#         pos_prior=0.003,
#         use_edge_attention=True,
#         use_batch_norm=True
#     )
    
#     model.summary()
#     print("\nModel ready for training!")