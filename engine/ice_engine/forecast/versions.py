from math import log

from ice_engine.forecast.score import goals as goal_rules


class TimeEvaluation:
    r3 = goal_rules
    SERIES = r3.SERIES
    FORECAST = "d2522db75280aadfc6aae13b14959c48b51d429ae2f4cecedbb18421e68f4837"
    A11_VERSION = "bae427738b621ec28cd4b7c873d0fe5394502cc2f9a940ea0ab7dd4ada21b017"
    OBSERVATION = "8df8d5cce30917b4a3f62ce1e2b177a9a13bb2bd9658596064d8c6684d6e8dda"
    A11, OLD, ANCHOR = r3.METHODS


class GoalMixture:
    a1 = TimeEvaluation
    SERIES = a1.SERIES
    A11, ANCHOR, MIX = a1.A11, a1.ANCHOR, "DIRECT_SG_MIX"
    ALPHA, SEED, BATCH = 0.6077393209445671, 120291126, 512
    BUDGETS, STREAMS = (32768, 65536), (0, 1)
    NUMERICAL = dict(
        a1.r3.NUMERICAL,
        seed=SEED,
        budgets=BUDGETS,
        streams=STREAMS,
        primary_stream=0,
        batch=BATCH,
        full_joint_nll_abs=1e-6,
        reference_nll_abs=1e-8,
    )


class ScoreEvaluation:
    r4 = GoalMixture
    SERIES = r4.SERIES
    R4_FORECAST = "be2b8078d83f912b24cb49e202665a251ef3df3e3e027b57e41c2c091a81d110"
    ANCHOR, MIX, A11 = r4.ANCHOR, r4.MIX, r4.A11
    DIRECT, SHAPE = r4.a1.r3.DIRECT, "SHAPE_MIX"
    OBSERVATION = r4.a1.OBSERVATION
    CLIMATE, POSTHOC, SIMPLE = "WDL_CLIMATE", "WDL_POSTHOC_1", "GOAL_FEAS_SIMPLE"
    OUTCOMES = ("home_win", "draw", "away_win")


class DrawCalibration:
    r5 = ScoreEvaluation
    SERIES = r5.SERIES
    FORECASTS = {
        r5.ANCHOR: r5.r4.a1.FORECAST,
        r5.A11: r5.r4.a1.A11_VERSION,
        r5.MIX: r5.R4_FORECAST,
        r5.DIRECT: "36e061c6572973f17d6fbef1cf3476788695a22d3e0071eadfe1da120938f04f",
        r5.SIMPLE: "be6bd164cf98c2d1591bfd34beddd18639cd82163f6a4b9bc4c8fbeac846ab43",
        r5.SHAPE: "573f3cbce7a6a5b75d611d2d9ceedfe8aff8afdb702f4c1f653bda8775f0c10b",
    }
    DRAW = "DIRECT_SG_DRAW"
    OBSERVATION = r5.OBSERVATION
    DOMAIN = (-log(4.0), log(4.0))
    MOMENT_DEGREE = 72
    SEED = 20261201
    ANALYTIC = r5.r4.a1.r3.NUMERICAL
    NAMES = r5.OUTCOMES


class PlayerGoals:
    r6 = DrawCalibration
    SERIES = r6.SERIES
    PROTOCOL = "CONDITIONAL_PERSONAL_GOALS_1"
    SPEC_SHA = "03e4a9a2822592bb95232c203f4785534eeeeb3de894930539345f5d373394de"
    DRAW_VERSION = "3a229ff46996519d9f172e8b676218ea9eb443d77540bc1afcfa5fcf4eec545a"
    B = 0.40248225440080077
    OBSERVATION = r6.OBSERVATION
    DRAW = r6.DRAW
    EQUAL, ROLE, PERSONAL = "DRAW_GOAL_EQUAL", "DRAW_GOAL_ROLE", "DRAW_GOAL_PERSONAL"
    METHODS = (DRAW, EQUAL, ROLE, PERSONAL)
    SEED = 20261207
    BLOCKS = 8
    NEW_EVENTS = ("BOTH_SELECTED_PLAYERS_GOAL_GE_1", "SELECTED_HOME_PLAYER_GOAL_GE_1_AND_HOME_WIN_REG")


class RosterCoverage:
    r7 = PlayerGoals
    SERIES = r7.SERIES
    PARENT_ID = dict(
        calculation_key="46526c5e7440bfd5bdf2476588a73181ca6f812655b3b8ee8bcc6f12ab4d3a46",
        protocol_id=r7.PROTOCOL,
        protocol_version="79f5962fade5ad3e875a2241fc93691ad84155c7341858c6263fd1a7b94eb068",
        forecast_version="4b0b082da58618cd3d825aebb830a277ba7f511e0ccac07d16aaec17f66e9dfd",
        parameter_version="e76564e0afeac56229176373897fab7e28c639fe85d480c206592c770e6e441b",
        evaluation_version="ed08cc7662c332421439bc1931b41172cc191dbbff5f4e2b9b904826e1570f83",
        release_version="59d8b3ce7e4d25fb5fcdd0af59ac8a10d0728586622410564b0e08773655e14c",
        observation_version=r7.OBSERVATION,
        spec_sha256=r7.SPEC_SHA,
    )


class ObservationVersions:
    r8 = RosterCoverage

    r7 = r8.r7
    r6 = r7.r6
    r5 = r6.r5
    SERIES = r8.SERIES
    PROTOCOL = "OBSERVATION_AND_FROZEN_EVALUATION_1"
    SPEC_SHA = "e49c8b4e03499357385ff753989a94ca7fa3c0d72183e887e1334b49cfdf10f1"
    PERSONAL = r7.PERSONAL
    DRAW = r7.DRAW
    ANCHOR = r5.ANCHOR
    SIMPLE = r5.SIMPLE
    MIX = r5.MIX
    OLD = r7.OBSERVATION
    VERSIONS = {
        PERSONAL: r8.PARENT_ID["forecast_version"],
        DRAW: r7.DRAW_VERSION,
        ANCHOR: r6.FORECASTS[ANCHOR],
        SIMPLE: r6.FORECASTS[SIMPLE],
        MIX: r6.FORECASTS[MIX],
    }
    NO_EXACT = "OBSERVATION_NO_NEW_EXACT_FACTS"


class Calculation:
    r9 = ObservationVersions

    r7, r6, r5 = r9.r7, r9.r6, r9.r5
    SERIES = r9.SERIES
    PARENT = "2026-12-01_12050ad60d304fd6aa11225e2855c1e6"
    R9_MAIN = dict(
        run_id=PARENT,
        calculation_key="4060e2aff8ce2ceccb4a462e5f4939de473a1dd74b59e24760d490c53e613aba",
        protocol_id=r9.PROTOCOL,
        protocol_version="7c55aa64c9b8293dabcc5e11598a6ed1b4230e3b49b1129632b6866a0a30c7e4",
        observation_version_original=r9.OLD,
        observation_version_R9="2792dc08bad9ae8292394201212b74e8bbdb799b569cc06b5f1b174e0556dd57",
        evaluation_version_R9="a7f443d9319448118d38d706cd16631c43d6a1b4c787f313c59b443a5b3d1e7a",
        status=r9.NO_EXACT,
        technical_acceptance="PASS",
        spec_sha256=r9.SPEC_SHA,
    )
    LAWS = r9.VERSIONS | {
        r7.EQUAL: "50368cc4f806994001496858a3639500729386a3cc29588e141308d0bed3071c",
        r7.ROLE: "c13490f1d67117c6ee383b03282cbdde7edb593aeaed82d1fa070559abbea03b",
    }
    B, TAU, ROLE_PRIOR = r7.B, 150, 200
    SEED, BUDGET, BLOCKS, STREAMS = r7.SEED, 32768, r7.BLOCKS, (0, 1)
    TOL = dict(
        synthetic=1e-12,
        probability=1e-9,
        log_probability=1e-8,
        mass=1e-8,
        tail_pair=1e-8,
        pair_first_moment=1e-6,
        personal_first_moment=1e-7,
        evaluation=1e-10,
    )


class ModelVersions:
    r10 = Calculation

    r9, r7, r6, r5 = r10.r9, r10.r7, r10.r6, r10.r5
    SERIES = r10.SERIES
    PERSONAL = r7.PERSONAL
    DRAW = r7.DRAW
    ANCHOR = r9.ANCHOR
    OPTIMIZED = "c4be0b331243abca7720c437445331a544a421d85e1f1314ba78425c257d387a"
    REFERENCE = "53b38cc442ca3178d576de1cb279b77dde9a61c4473338ba2f6d0d26e9ffd605"
    NUMERICAL = "f2370a1b29e484872fd8b294ae93233e15032d51c2b74ec700c32653a519ac8f"
    LAWS = r10.LAWS | {r5.A11: r6.FORECASTS[r5.A11], r5.DIRECT: r6.FORECASTS[r5.DIRECT]}


class Comparison:
    STAGE = "personal_comparison"
    PARENT = "2026-12-02_c3da2d6035a04667bc67a1be23c0e1c8"
    PARENT_MANIFEST = "6709e04e7b54d9414a5f03b72c11df499b018201449d4bdd02a6bb0ece221dfa"
