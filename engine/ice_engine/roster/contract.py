from ice_engine.baselines.contract import FIT_SPLITS, RESIDUALS
SCHEMA = "nhl.time_bank.1"
ROLE_CODES = ("F", "D")
MAX_SLOT = 3600
MAX_BUDGET = 6 * MAX_SLOT
WINDOW = 20
PRIORS = {"shape": [12, 6, 0, 0], "shape_weight": 2, "outside_seconds": [900, 1100],
          "center_seconds": [900, 1100], "error_seconds": [150, 150], "typical_budget": 17400,
          "spread_prior_observations": 50}
ROSTER = dict(seed=905528, budgets=[16, 32, 64], support_mass_numerator=1, support_mass_denominator=50,
              recency_days=35, club_fallback_min=3)
RANDOM = dict(seed=519902, paired_signs=[1, -1], amplitude_max=360, version="disjoint_symmetric_pairs.v1")
T0, FIXED, RANDOM_METHOD = "T0_INDEPENDENT", "T5_FIXED", "T5_RANDOM"
