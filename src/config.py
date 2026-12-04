# Configuration for training and inference

# Generator model
GENERATOR_MODEL = 'convnext_base'

# Image size
IMAGE_SIZE = 256

# Which channels to predict (if empty, predicts all channels) - default are the relevant markers from CODEX panel
CHANNELS_TO_PREDICT = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 17, 18, 19, 21, 22, 24, 27, 28, 29]

if len(CHANNELS_TO_PREDICT) > 0:
    N_CHANNELS = len(CHANNELS_TO_PREDICT)
else:
    N_CHANNELS = 30

# Model checkpoint
CHECKPOINT_DIR = 'checkpoints'

# Resume training from checkpoint (set to None to start from scratch)
RESUME_CHECKPOINT = None

# Inference checkpoint paths (for reference)
CHECKPOINT_PATH = "checkpoints/sep-22_pwu_all_codex.pth"

# H and E vectors for optional deconvolution / stain normalization (not used in this paper)
TRAINING_H_VECTOR_OD = [0.5090, 0.9082, 0.6328]
TRAINING_E_VECTOR_OD = [0.2111, 0.4923, 0.3526]

# OTS direct H&E vectors
INFER_H_VECTOR_OD = [0.6091, 0.8467, 0.5108]
INFER_E_VECTOR_OD = [0.2465, 0.4081, 0.2806]

# Training hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 100
NUM_WORKERS = 16
MACENKO = False # H and E stain normalization not used

# CSV split files
TRAIN_CSV = '/splits/train.csv'
VAL_CSV = '/splitsval.csv'
TEST_CSV = '/splits/test.csv'

INFER_OUTPUT_DIR = 'path/to/predictions'