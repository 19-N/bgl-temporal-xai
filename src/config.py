from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
BGL_LOG = DATA_RAW / "BGL.log"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
WINDOWS_DIR = PROCESSED_DIR / "windows"
METADATA_FILE = PROCESSED_DIR / "phase1_metadata.json"
FIGURES_DIR = ROOT / "reports" / "figures"
EDA_FIGURE = FIGURES_DIR / "phase1_eda_summary.png"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20
WINDOW_SIZE = 100
RANDOM_SEED = 42

# Phase 2 frozen Drain3 configuration. The 50-message TRAIN-only sample
# contained decimal numbers and hexadecimal addresses, so these masks are fixed
# before any val/test result is inspected.
DRAIN_DEPTH = 4
DRAIN_SIM_TH = 0.5
DRAIN_MAX_CHILDREN = 100
DRAIN_FULL_SEARCH_STRATEGY = "never"
DRAIN_MATCH_STRATEGY = DRAIN_FULL_SEARCH_STRATEGY
DRAIN_MASKING_RULES = [
    (r"(?<![A-Za-z0-9])0x[0-9A-Fa-f]+(?![A-Za-z0-9])", "HEX"),
    (r"(?<![A-Za-z0-9])(?:[0-9A-Fa-f]{8,})(?![A-Za-z0-9])", "HEX"),
    (r"(?<![A-Za-z0-9])[+-]?[0-9]+(?:\.[0-9]+)?(?![A-Za-z0-9])", "NUM"),
]

PARSED_DIR = PROCESSED_DIR / "parsed"
SPLIT_TEMPLATES_DIR = PARSED_DIR
PHASE2_METADATA = PROCESSED_DIR / "phase2_metadata.json"

# Phase 3a frozen classical baseline settings.
FEATURE_HASH_N = 2**16
LR_C = 1.0
LR_MAX_ITER = 1000
BOOTSTRAP_RESAMPLES = 1000

# Phase 3b frozen neural configuration.
TORCH_CPU_THREADS = 12
EMBED_DIM = 64
GRU_HIDDEN_DIM = 64
ATTENTION_DIM = 128
NEURAL_DROPOUT = 0.2
NEURAL_LR = 1e-3
NEURAL_BATCH_SIZE = 64
NEURAL_MAX_EPOCHS = 12
EARLY_STOP_PATIENCE = 2
NEURAL_SEEDS = (42, 43, 44)
TOK_HASH_BUCKETS = 2**16
TOK_MAX_TOKENS_PER_MESSAGE = 32

# Phase 3c frozen explanation configuration.
EXPLANATION_TIE_BREAK = "earlier_position"
EXPLANATION_LOO_METRIC = "logit_difference"
EXPLANATION_RANDOM_DRAWS = 20
EXPLANATION_ATT_RAND_DRAWS = 100
EXPLANATION_BOOTSTRAP_RESAMPLES = 1000
EXPLANATION_RANDOM_SEED = 42
EXPLANATION_K_VALUES = (1, 3, 5)
