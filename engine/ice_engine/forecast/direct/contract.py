from ice_engine.core.state import TABLES
from ice_engine.forecast.history import contract as previous

SERIES = previous.SERIES
STAGE, REVISION, PROTOCOL = "direct", "1.0", "vkr_recon_v1.protocol.1.5"
ROOT, STORE = f"models/training/{STAGE}", f"{TABLES}/direct_reconciliation"
PARENT = "2026-11-29_b6f79094be30448cb956303612ebdb02"
PARENT_ROOT = f"models/training/forecast/{PARENT}"
PARENT_MANIFEST = "2dd5a3067cae53f0eb4fb3c3dc08f9a9f9dbe36d1848bf162a05ca0af74616bb"
PARENT_FORECAST = "48300779bf8062c1f3bbeb5743f0f2f9b098ae8f041e3bbfbf8b38f36c6cdeeb"
COMMON, V2 = "COMMON_UNCHANGED", "VALID_V2"
A11, SHAPE = previous.A11, previous.SHAPE
TRAINING = {"DIRECT_COMMON": COMMON, "DIRECT_V2": V2}
TRAINER = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=100, learning_rate=.06,
               l2_regularization=5, early_stopping=False, random_state=13)
FEATURES = (
    "b0_shots", "d1_shots_per_hour", "t1_log1p_positive_seconds",
    "log1p_reg_seconds_5", "log1p_reg_seconds_20", "log1p_full_seconds_5", "log1p_full_seconds_20",
    "share_pp_20", "share_pk_20", "history_role_F", "history_role_D", "history_role_U", "reg_count_to_20",
    "days_since_last_play", "different_last_team", "no_reg", "no_full", "no_strength", "no_play",
    "roster_probability", "role_D", "home", "team_shots", "opponent_shots", "season_days",
)
