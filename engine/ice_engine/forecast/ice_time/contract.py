from ice_engine.forecast.counts import adaptive as pinned

STAGE, VERSION = "ice_time", "1.0"
SERIES, PROTOCOL = pinned.SERIES, pinned.PROTOCOL
SPEC = f"specs/{SERIES}/{STAGE}.md"
SPEC_SHA = "b8efa6c550819df1c9152a4700389d9e39b497a919e0cbaa66c9cce8c1beb25c"
REVIEW = "docs/reviews/model_quality_event_coverage_feasible.md"
REVIEW_SHA = "07d375a913bc713f03d078e77bfe0d283c8c0f4392f4043aaad823ff6369d94e"
DEFERRED = "2026-11-28_ad3d305c173a48bc968155386478d0d5"
DEFERRED_MANIFEST = "159c8a8e85a8749a0275b82daf9487548bc75f0a43577f92f00ca51c88511d0b"
DEFERRED_ZIP = "2d1bea0873afca0dc7a11a72027d541eb69f8d7ba758910d07b1990c633a4def"
RATE_RUN = f"models/training/individual/2026-11-28_c05a5fb22ff34f12ac4aee0acb4b892a"
NORMAL = "data/EDA/moneypuck.sqlite"
SOG,G,SG,FULL,TIME = pinned.SOG,pinned.G,pinned.SG,pinned.FULL,pinned.TIME
LEGACY, VOLUME, SEED = pinned.OBSERVATIONS,pinned.VOLUME,pinned.SEED
RIDGE, BANK, ROLE_MIN, ERROR_YEARS = .01, 32, 200, 3
