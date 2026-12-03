from contextlib import closing
from hashlib import sha256
import json
import zlib
from ice_engine.core.files import digest, json_bytes
from ice_engine.features.history import History as CoreHistory
from ice_engine.recovery.history import History as TimeHistory
from ice_engine.recovery.store import reader


class State:
    def __init__(self,settings,base=None,time=None):
        self.settings=settings
        self.base=base or CoreHistory(settings)
        self.time=time or TimeHistory()

    def freeze(self,frame):
        data={k:frame[k] for k in ("game_id","game_date","home","away","season")}
        frozen=self.base.freeze(data)
        pools=[dict(team_id=t,player_id=p["player_id"],pool_sha256=frozen.sides[t]["pool_sha256"])
               for t,rows in frozen.pools.items() for p in rows]
        _, extra=self.time.freeze(dict(data,as_of_date=frame["as_of_date"],split=frame["split"],
                                      pregame_sha256="COHERENT_RECOVERED_HISTORY"),pools)
        # Храним матчи отдельно, чтобы загружать состав на одну игру
        body=dict(core=frozen.logical(),time_and_roles=extra,max_history_date=self.base.max_history_date)
        payload=json_bytes(body)
        return frozen,payload,sha256(payload).hexdigest()

    def add(self,day,frozen,records):
        entries={}
        outcomes={}
        new_times=[]
        changes=[]
        for game_id,x in records.items():
            frame=x["frame"]
            entries[game_id]=(dict(game_id=game_id,game_date=day,game_type=2,home=frame["home"],away=frame["away"],
                              completion_status="RECONSTRUCTED_SUPPORTED"),frame["split"])
            sides=[]
            locations=[]
            skaters=[]
            teams={}
            for team,r in x["sides"].items():
                measures={m:r["counts"][m][0] for m in ("sog","goals")}
                sides.append(dict(team_id=team,**{m+"_reg":v for m,v in measures.items()},
                                  **{m+"_mask":int(v is not None) for m,v in measures.items()}))
                teams[team]=r["box"]
            for team,actor_id,v in x["actors"]:
                role=v["role"]
                measured=v["time"]
                if role not in {"SKATER","GOALIE"} or not (measured.get("full_play")==1 or measured.get("reg_play")==1):
                    continue
                proven={m:v["counts"][m][0] for m in ("sog","goals")}
                reg_seconds=measured.get("reg")
                locations.append(dict(player_id=actor_id,team_id=team,role=role,position=v["position"],
                    participation_status="PLAYED_REGULATION_CONFIRMED" if measured.get("reg_play")==1 else
                    "PLAYED_FULL_GAME_CONFIRMED", **{m+"_reg":w for m,w in proven.items()},
                    **{m+"_mask":int(w is not None) for m,w in proven.items()},
                    toi_reg_seconds=reg_seconds,toi_exact_mask=int(reg_seconds is not None)))
                old=self.base.last.get(str(actor_id))
                if old and old[1]!=[team] and len(old[1])==1 and role=="SKATER":
                    changes.append(dict(player_id=actor_id,from_team=old[1][0],to_team=team,
                            previous_date=old[0],previous_games=old[4],game_id=game_id,date=day))
                if role=="SKATER" and (raw:=x["skaters"].get((team,actor_id))) is not None:
                    ice=dict(raw)
                    ice["sog"]=[proven["sog"]]
                    ice["goals"]=[proven["goals"]]
                    ice["time"]=dict(raw["time"],reg=reg_seconds)
                    skaters.append(ice)
            outcomes[game_id]=dict(team_game_facts=sides,player_game_facts=locations)
            new_times.append(dict(id=game_id,teams=teams,skaters=skaters,lines=x["lines"]))
        self.base.update(day,frozen,outcomes,entries)
        if new_times:
            self.time.remember(day,new_times)
            # Если данных о двух вратарях нет, сохраняем проверенный статус
            # или null. В знаменатель включаем только известные случаи
            for game_id,item in records.items():
                for team,r in item["sides"].items():
                    target=next(row for row in reversed(self.time.keeper[team]) if row[1]==game_id)
                    target[3]=r["goalie_replacement"]
        return changes

    def seal(self):
        a,h1=self.base.seal()
        b,h2=self.time.pack()
        return a,b,h1,h2,digest([h1,h2])

    @classmethod
    def restore(cls, settings, previous):
        if previous is None:
            return cls(settings)
        with closing(reader(previous[0])) as db:
            a,b,h1,h2,total=db.execute("SELECT * FROM history_checkpoint").fetchone()
        if total!=previous[1] or total!=digest([h1,h2]):
            raise RuntimeError("CHECKPOINT_STATE_DIGEST_MISMATCH")
        raw=zlib.decompress(b)
        if sha256(raw).hexdigest()!=h2:
            raise RuntimeError("TIME_ROLE_CHECKPOINT_CORRUPT")
        return cls(settings,CoreHistory.restore(settings,a,h1),TimeHistory(json.loads(raw)))
