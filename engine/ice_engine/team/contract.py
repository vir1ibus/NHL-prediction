from itertools import product
from ice_engine.baselines.contract import CHANNEL, DEV, FIT_SPLITS, FORECAST_SPLITS, INITIAL, PROTOCOL, SCOPE
FORMAT = "nhl.team_joint.1"
BASE, BOTTOM, P0 = "B0_TEAM", "B0_BU", "J6_SUPPORT_R2_M10"
REG, IND, MIX = "T7_REG", "T7_MARG_IND", "T7_MIX"
SOG, GOALS, JOINT, FULL = "TEAM_SOG", "TEAM_GOALS", "TEAM_JOINT_SG", "FULL_SOG_MASK"
WINDOWS = (5, 10, 20)
HISTORY_STATS = ("mean_sog_for", "mean_sog_against", "mean_goals_for", "mean_goals_against")
FEATURES = tuple(f"{stat}_{n}" for n in WINDOWS for stat in HISTORY_STATS) + (
    "opponent_mean_sog_against_20", "opponent_mean_goals_against_20", "rest_difference_cap14",
    "first_game_of_season", "prior_matches_20")
RELEASE_VERSIONS = {
    "data_version": "bb76aca905122201761e98d27a10e3322098f5e5211c617cc7f301f1ce0483dc",
    "target_version": "dc4ad92181e7199d49685bf5e9a345f171a440a6b1032f6774ce9ed737175489",
    "feature_version": "e19d722a1526d1f44cf8afbc1650925bf7f4275722b7f400ff894f13a90ef179",
    "evaluation_key_version": "b0182fa31d2c771eda9a92af8643ee912f841ac71b27b5c5755833da23094bf1",
    "split_id": "bdd6275b4f1d9d853a5cbfd1f37db0be737a80e05d767284012c8b6b8f6e647f",
    "candidate_pool_version": "66c2e9ad15ff258320f8b1756c641ea1f8fe958e61bbebfcdd98f49aadabdf36",
    "flex_law": "cbf3e9c90f927b3899a52e6a96f79e0ddca3fdbab7cbb9d030db3d75f57e213a",
    "flex_mixture": "470e4952b085610a862341f302203d3cac11c4a8caec2c5b89b2bdcc3be14d28",
}
L2, MIN_REG, MIN_FACTOR, LOOKBACK = 1., 250, 250, 365
SCALE = (0., .05, .10, .20)
FACTOR_GRID = tuple(product(SCALE, repeat=2))
CALIBRATION_NODES = 65
TIE, MAX_GUARD, PILOT_MAX = 1e-8, 1., 1e-4
MASS, FIRST, EXACT = 1e-8, 1e-6, 1e-9
GRID_TAIL = 1e-9
TRAIN_POLICY = dict(min_side_rows=MIN_REG, L2=L2, reference="BOS when present, else first sorted training team",
                    imputation="training mean", scale="training population SD after mean imputation, or 1",
                    fallbacks=["team effects", "saved B0_TEAM"], cold_conversion=.085,
                    sparse_conversion="(G+1)/(S+2), or cold fixed prior at S=0",
                    maxiter=480, ftol=5e-14, gtol=2e-5)
