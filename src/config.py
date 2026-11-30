from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

COMPETITION = "nfl-big-data-bowl-2027"
RANDOM_SEED = 42
RAW_FILES = DATA_RAW / COMPETITION / COMPETITION

POSITIONS = ("WR", "CB")
FRAME_SECONDS = 0.1
MAX_SPEED = 12.0
MAX_ACCEL = 15.0
SMOOTH_WINDOW = 5
CUT_MIN_ANGLE = 30.0
MIN_PLAYS = 50
CB_MATCH_MAX_DIST = 8.0
CB_MATCH_MAX_LATERAL = 3.0
CB_TRAIL_DELAY_FRAMES = 5
CB_MAX_GAP_AT_BREAK = 5.0
MIN_CB_PLAYS = 10
TARGETS = {"WR": "sep_over_expected", "CB": "trail_gain"}
MODEL_FEATURES = ["z_top_speed", "z_peak_accel", "z_peak_decel", "z_cut_speed_retention", "z_cut_recovery_time"]
