from contextlib import closing
import json
from pathlib import Path
from ice_engine.baselines.storage import unpacked
from ice_engine.core.files import digest, file_hash
from ice_engine.core.state import inside
from ice_engine.recovery.raw import immutable_snapshot
from ice_engine.recovery.store import reader
from . import contract as c
from ice_engine.team.parent import check

CLOCK = ("time_allocation_parameters", "roster_scenarios", "time_budget", "time_components")
LAWS = {"component": ("parent", "joint_components"), "reserve": ("r1", "support_parameters"),
        "flex": ("flex", "flex_parameters"), "team": ("team", "team_law")}
DEPENDENCIES = {"baseline": "issued", **{k: v[1] for k,v in LAWS.items()}, **{k:k for k in CLOCK}}
SOURCE_PARTS = {c.P0: ("baseline", "component", "reserve", "flex", *CLOCK), c.MIX: ("team",),
                c.BASE: ("baseline",), c.BOTTOM: ("baseline",), c.B0_PLAYER: ("baseline",),
                c.REG: ("team",), c.IND: ("team",)}


class VerifiedFiles:
    """Кэшируем сведения о прочитанных данных.
    Перед каждым обращением проверяем файл."""
    def __init__(self, project, receipts):
        self.project = Path(project).resolve()
        self.receipts = receipts
        self.checked = {}
        self.hash_reads = 0

    def get(self, ref):
        r = self.receipts[ref]
        p = inside(self.project,ref)
        try:
            current = immutable_snapshot(p)
        except FileNotFoundError as error:
            raise ValueError(f"T8_REQUIRED_OBJECT_MISSING. {ref}") from error
        check(r["size_bytes"] == current[0],"T8_OBJECT_SIZE_CHANGED. "+ref)
        if ref not in self.checked:
            check(file_hash(p) == r["sha256"],"T8_OBJECT_HASH_CHANGED. "+ref)
            self.checked[ref] = current
            self.hash_reads += 1
        else:
            check(current == self.checked[ref],"T8_OBJECT_CHANGED_AFTER_READ. "+ref)
        return p

    def packed_row(self,ref,table,day,gid,stamp=None):
        table_id = "game_id" if table=="issued" else "gid"
        check(table in {*DEPENDENCIES.values(),"pregame","coordinates","observation","likelihood","evaluation"},
              "T8_UNREGISTERED_LOGICAL_TABLE")
        with closing(reader(self.get(ref))) as db:
            row = db.execute(f"SELECT sha256,body FROM {table} WHERE day=? AND {table_id}=?",(day,gid)).fetchone()
        check(row is not None and (stamp is None or row[0]==stamp),
              f"T8_OBJECT_ROW_MISSING_OR_CHANGED. {table}/{gid}")
        return unpacked(row[1],row[0])

    def kernel(self,ref,kernel_sha):
        with closing(reader(self.get(ref))) as db:
            line = db.execute("SELECT payload FROM quadrature WHERE sha256=?",(kernel_sha,)).fetchone()
        check(line is not None,"T8_TEAM_KERNEL_MISSING")
        raw = json.loads(line[0])
        check(raw["sha256"]==kernel_sha==digest({k:v for k,v in raw.items() if k!="sha256"}),
              "T8_TEAM_KERNEL_CHECKSUM_CHANGED")
        return raw
