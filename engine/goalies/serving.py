

from app.backend.frozen import goalie
from ice_engine.core.files import file_hash, read_json

from .base import RULES
from .projections import (
    active as active,
    actual as actual,
    actual_sides as actual_sides,
    display_roster as display_roster,
    goalie_row as goalie_row,
    loaded as loaded,
    lookup,
    parameters as parameters,
    read_projection as read_projection,
    sample_data as sample_data,
    stored_card as stored_card,
)
from .upcoming import view as attached


def view(root, gid, version, kind, *, reader=None, research=None, side=None, player_id=None, metric=None):
    reference = lookup(root, gid, version)
    if reference is None:
        try:
            return attached(root,gid,version,kind,research,side,player_id,metric,reader)
        except (ValueError,TypeError,KeyError,OSError,ArithmeticError,IndexError,EOFError):
            return None
    folder, card = reference
    if research is not None and card["key"] != research:
        return None
    result = dict(game_id=gid, release_id=version, research_id=card["key"], stat_scope="REGULATION_P1_P3",
                  mode="GOALIE_RESEARCH", goalie_ids=[r["id"] for s in card["sides"] for r in s if r["id"]])
    result["context"] = dict(game_id=gid,scope=result["stat_scope"],mode="GOALIE_RESEARCH",
        parent_release_id=version,release_id=card["key"],law_fingerprint=card["key"],law_id=RULES["version"],
        model_policy_id=folder.name,elo_alpha=read_json(folder / "model.json")["effect"]["alpha"],
        origin="RESEARCH_ONLY",selection_policy_version="parent-exact-v1")
    return goalie(root, gid, version, card, result, kind, side, player_id, metric)
