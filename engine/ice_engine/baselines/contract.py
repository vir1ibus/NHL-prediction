from ice_engine.core.state import SERIES
from ice_engine.recovery.facts import RESIDUALS
PROTOCOL = f"{SERIES}.protocol.1.2"
CHANNEL = "COHERENT_RECOVERED"
MODE = "REC_COHERENT_FULL"
INFORMATION = "reconstructed_history"
SCOPE = "regulation"

INITIAL, OOF, DEV = "INITIAL_HISTORY", "OOF_GATE_TRAIN", "DEV_VALIDATION"
FORECAST_SPLITS = (OOF, DEV)
FIT_SPLITS = (INITIAL, *FORECAST_SPLITS)

SETTINGS = {
    "window": 20, "prior_games": 5, "team_weights": [0.5, 0.5],
    "cold_personal_sog": {"F": 1.65, "D": 1.1, "U": 1.45},
    "cold_positive_seconds": {"F": 900, "D": 1100, "U": 960},
    "cold_team_sog": 30.0, "cold_reg_budget": 17400,
    "cold_goal_conversion": 0.085, "positive_sog_floor": 0.001,
    "residual_cold_sog": dict(zip(RESIDUALS, [1.0, 0.02, 0.01, 0.01])),
    "expected_time_scenario_weight": 0.9,
    "joint_cold_scales": {"player_sog": 2.0, "player_goals": 0.75, "team_sog": 8.0, "team_goals": 2.0},
    "mass_tolerance": 1e-8, "analytic_crps_abs_tolerance": 1e-6,
}
