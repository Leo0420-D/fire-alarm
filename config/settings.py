"""
Global configuration for the fire alarm system.
All modules import settings from here — single source of truth.
"""
from pathlib import Path
import torch


# =============================================================================
# Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
ALERTS_DIR = PROJECT_ROOT / "alerts"
LOGS_DIR = PROJECT_ROOT / "logs"

# =============================================================================
# Device
# =============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"  # automatic mixed precision (FP16)

# =============================================================================
# Classifier Model (ConvNeXt — the "视觉大模型")
# =============================================================================
CLASSIFIER_NAME = "convnext_tiny"
CLASSIFIER_WEIGHTS = "convnext_tiny_22k_1k_384"  # ImageNet-22k pretrained (requires HF access)
LOCAL_WEIGHTS_DIR = str(CHECKPOINT_DIR)  # check here first for offline weights
CLASSIFIER_NUM_CLASSES = 4
CLASSIFIER_IMG_SIZE = 224
CLASSIFIER_DROPOUT = 0.2
CLASSIFIER_BATCH_SIZE = 16
CLASSIFIER_LR = 5e-5
CLASSIFIER_WEIGHT_DECAY = 0.05
CLASSIFIER_EPOCHS = 50
CLASSIFIER_WARMUP_EPOCHS = 3
CLASSIFIER_EARLY_STOP_PATIENCE = 7
CLASSIFIER_GRAD_ACCUM = 2  # effective batch = 32

# Class labels
CLASS_NAMES = [
    "dangerous_fire",
    "safe_lab_equipment",
    "smoke_only",
    "no_hazard",
]

# Focal Loss class weights: heavier penalty on misclassifying dangerous_fire
CLASS_LOSS_WEIGHTS = [1.5, 1.0, 1.2, 0.5]

# =============================================================================
# Detector Model (YOLOv8)
# =============================================================================
DETECTOR_NAME = "yolov8s.pt"
DETECTOR_IMG_SIZE = 640
DETECTOR_CONF_THRESH = 0.35
DETECTOR_IOU_THRESH = 0.45
DETECTOR_BATCH_SIZE = 16
DETECTOR_EPOCHS = 100
DETECTOR_LR = 0.01

DETECTION_CLASS_NAMES = [
    "fire",
]

# =============================================================================
# CPU Fallback
# =============================================================================
CPU_FALLBACK_CLASSIFIER = "mobilenet_v3_small"
CPU_FALLBACK_DETECTOR = "yolov8n.pt"
CPU_IMG_SIZE = 320

# =============================================================================
# Camera / Video Source
# =============================================================================
CAMERA_SOURCE = 0                # 0 = default webcam, or path to video file, or RTSP URL
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS_TARGET = 30
FRAME_SKIP = 0                   # process every N-th frame (0 = all)

# =============================================================================
# Alert Decision Engine
# =============================================================================
ALERT_WINDOW_SIZE = 10           # sliding window: number of recent frames
ALERT_CONFIRMATIONS_NEEDED = 7   # frames with danger to trigger CRITICAL alarm
ALERT_WARNING_THRESHOLD = 3      # frames with danger to trigger WARNING
ALERT_COOLDOWN_SECONDS = 30      # minimum interval between consecutive critical alarms

# =============================================================================
# Visualization
# =============================================================================
COLORS = {
    "flame": (0, 0, 255),
    "smoke": (128, 128, 128),
    "bunsen_burner": (0, 255, 0),
    "hot_plate": (255, 255, 0),
    "person": (255, 0, 0),
    "dangerous_fire": (0, 0, 255),
    "safe_lab_equipment": (0, 255, 0),
    "smoke_only": (128, 128, 128),
    "no_hazard": (200, 200, 200),
}

# =============================================================================
# Alerts
# =============================================================================
ALERT_SOUND_ENABLED = True
ALERT_SOUND_FILE = None          # None = use system beep; set to .wav path to override
ALERT_WIN_TOAST_ENABLED = True
ALERT_WEBHOOK_ENABLED = False
ALERT_WEBHOOK_URL = ""           # HTTP POST endpoint for lab integration

# =============================================================================
# Ensure output directories exist
# =============================================================================
for _d in [CHECKPOINT_DIR, ALERTS_DIR, LOGS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
