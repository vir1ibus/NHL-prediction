from ice_engine.baselines.contract import FIT_SPLITS, RESIDUALS
PF, RF, FIXED, RANDOM, SHARED, IND = ("J6_PARENT_FIXED","J6_RATE_FIXED","J6_FIXED","J6_RANDOM","J6_SHARED","J6_FACTOR_IND")
MAIN = (PF, RF, FIXED, RANDOM, SHARED, IND)
RATE_SETTINGS = dict(window=20,tau_seconds=3600,role_prior_seconds=14400,
                     cold_rates={"F":6.0,"D":4.0,"U":5.0}, positive_min_per60=0.05,
                     context=dict(exponent=0.5,low=0.85,high=1.15,prior_games=10))
PI_SETTINGS = dict(window=20,kappa=50,role_prior_shots=200,cold=0.085)
FACTOR = dict(history_min=120,shrink=120,minimum_z=1.0,max_amplitude=0.20,
              independent_permutations=1,seed=1226038)
NUMERIC = dict(budget_nodes=[2,4,8],production_nodes=8,budget_seed=161193,second_seed=993915,
               scenario_count=512,scenario_seed=517061,tail_arc_tolerance=2e-7,mass_tolerance=1e-8,
               personal_crps_tolerance=0.005,team_crps_tolerance=0.01,nll_tolerance=0.01,
               bank_rule="All weighted parent roster atoms retained. B uses exact full support when small, otherwise "
                         "a stratified grid of up to two adjacent existing atoms per stratum, preserving its exact mean. "
                         "The parent allocation and signed vectors are reconstructed before quadrature.",
               independent_factors="Within each time state, give every named and anonymous skater slot a separately "
                                   "permuted copy of the four-factor support. This integrates exact coordinate "
                                   "marginals and approximates joint independence, audited against its exact variance.")
