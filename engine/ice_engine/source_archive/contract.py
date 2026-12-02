from ice_engine.core.state import SERIES
from ice_engine.baselines.contract import OOF
from ice_engine.recovery.facts import RESIDUALS
from ice_engine.team.contract import BASE, BOTTOM, CHANNEL, DEV, FORECAST_SPLITS, FULL, GOALS, IND, INITIAL, JOINT, MIX, P0, PROTOCOL, REG, RELEASE_VERSIONS, SCOPE, SOG
FORMAT = "nhl.source_archive.1"
VERSIONS = RELEASE_VERSIONS | dict(
    team_mean="ffd681701ec78cf81e61454c84e8ca7aa5211aa519662b7be130cdbc39067572",
    team_conversion="1df81e4396cace57d542efc86958dbd279d11d0aac632877da18313bd066f16c",
    team_factor="449a970bd5d527f832af5d71a65580aa9014fbc0b650446cc0435001f02a26be",
    team_law="16386655ad713aded2e99defddcaddca9e4577c48916d0edb64e0d02f62e51d3",
    team_features="b5e482add5b8610a59381cea2dc031286896c93dadd74342d6de7f66f3e38b30",
    team_evaluation="4394bca36fa3860444ac78bd15a3b55c28059d29dc646fe4c60ccf2fc047435c")
B0_PLAYER, ROLE = "B0_PLAYER", "ROLE_SOURCE"
SOURCES = (P0, MIX, BASE, BOTTOM)
BRANCH_MASS = (.90, .095, .005)
SEED, EXACT, MEANS_TOLERANCE = 4028128, 1e-9, 1e-8
METHODS = ("volume_SOG", "volume_G", "joint_team_SG", "team_marginal", "joint_sample")


def capabilities(source):
    out = dict.fromkeys(METHODS, source in (*SOURCES, REG, IND))
    out.update(personal_marginal=source in (P0, BOTTOM, B0_PLAYER), full_SOG=source in (P0, BOTTOM),
               allocation_SOG=source in (P0, BOTTOM), conditional_hidden_SOG=source == P0,
               conditional_scenario_SOG=source == P0, conditional_on_goals="NOT_IMPLEMENTED",
               coordinate_sample=source == B0_PLAYER)
    return out
