from collections import defaultdict

SITUATIONS=("all","5on5","5on4","4on5","other")


def integer(x, low=0, high=None):
    return int(x) if isinstance(x,(int,float)) and not isinstance(x,bool) and x%1==0 and x>=low and (high is None or x<=high) else None


def resolved(channel):
    v,status,_,reason=channel
    return integer(v) if status!="CONFLICT" else None


def clock_scope(full,reg,delta,scope):
    if reg is not None and 0<=reg<=3600:
        return (reg,reg,reg,"EXACT")
    if full is None:
        return (None,None,None,"NO_VERIFIED_FULL_TIME")
    if scope=="REG60":
        return (None,None,None,"REGULATORY_CLOCK_NOT_PROVED")
    if delta is None or scope not in ("OT","SO"):
        return (None,None,None,"EXTRA_DURATION_OR_SCOPE_UNKNOWN")
    lo,hi=max(0,full-delta),min(3600,full)
    return (None,lo,hi,"BOUNDED_BY_FULL_AND_EXTRA") if lo<=hi else (None,None,None,"CLOCK_CONFLICT")


def regulation_delta(meta):
    d=meta["duration"]["details"]
    known=integer(d.get("d"),3600,3900)
    return known-3600 if known is not None and d.get("completion") else None


def full_features(proof, raw):
    full=integer(proof.get("full"),1,3900)
    if not raw:
        return full,None,None,"NO_NORMALIZED_SITUATIONS"
    one={}
    for key,items in raw.items():
        values={x[0] for x in items}
        if len(values)!=1:
            return (None if key=="all" else full),None,None,"CONFLICTING_DUPLICATE_SITUATION"
        one[key]=integer(next(iter(values)),0,3900)
    if full is None or one.get("all")!=full:
        return full,None,None,"FULL_CHANNEL_SCOPE_NOT_RECONCILED"
    four=[one.get(key) for key in SITUATIONS[1:]]
    if None in four or sum(four)!=full:
        return full,None,None,"SITUATIONAL_SUM_NOT_PROVED"
    return full,one["5on4"],one["4on5"],"SAME_DOMAIN_PARTITION"


def role_of(position):
    return "D" if position=="D" else "F" if position in ("C","F","L","R","LW","RW") else "U"


def actor(team,pid,player_data,raw,old_rate,old_pi,delta,kind,history,duplicate):
    shots,goals=(resolved(player_data["counts"][k]) for k in ("sog","goals"))
    if shots is not None and goals is not None and goals>shots:
        goals=None
    t=player_data.get("time",{})
    exact=integer(t.get("reg"),0,3600)
    if exact is not None and t.get("reg_play")!=(1 if exact else 0):
        exact=None
    full,pp,pk,feature=full_features(t,raw)
    reg,lo,hi,clock=clock_scope(full,exact,delta,kind)
    old_proof=player_data.get("source_proof",{})
    eligible=history and not duplicate and player_data["role"]=="SKATER"
    admitted_rate=bool(eligible and reg and shots is not None)
    admitted_time=bool(eligible and reg)
    joint=bool(eligible and shots is not None and goals is not None)
    good_name=player_data["role"]=="SKATER" and not duplicate
    return dict(team=team,player=pid,role=role_of(player_data.get("position")),kind=player_data["role"],S=shots if good_name else None,
                G=goals if good_name else None,T=reg if good_name else None,F=full if good_name else None,
                PP=pp if good_name else None,PK=pk if good_name else None,lo=lo,hi=hi,clock=clock,feature_status=feature,
                raw_clock=[[*v] for v in raw.get("all",[])],proof=old_proof,S_status=player_data["counts"]["sog"][1],
                G_status=player_data["counts"]["goals"][1],old_rate=old_rate,old_pi=old_pi,D1=admitted_rate,T1=admitted_time,
                compatible_sg=joint,duplicate_team=duplicate,known_available_at=None,
                reason=("DUAL_TEAM" if duplicate else "NO_HISTORY_GRANT" if not history else "NON_SKATER" if not good_name else
                        "EXACT" if admitted_rate else "SOG_UNAVAILABLE" if shots is None else "NO_POSITIVE_EXACT_REG_TIME"))


def historical_only(team,pid,rate,pi):
    return dict(team=team,player=pid,role=(rate or pi)[0],kind="HISTORICAL_ONLY",S=None,G=None,T=None,F=None,
                PP=None,PK=None,lo=None,hi=None,clock="NO_PLAYER_PROOF",feature_status="NO_PLAYER_PROOF",
                raw_clock=[],proof={},S_status="UNAVAILABLE",G_status="UNAVAILABLE",old_rate=rate,old_pi=pi,
                D1=False,T1=False,compatible_sg=False,duplicate_team=False,known_available_at=None,
                reason="PRIOR_TRAINING_RECEIPT_ONLY")


def read_raw(db,gids):
    by_game,team,event=defaultdict(lambda:defaultdict(lambda:defaultdict(list))),defaultdict(dict),{}
    for start in range(0,len(gids),250):
        ids=gids[start:start+250]
        sql=",".join("?" for _ in ids)
        for row in db.execute(f"SELECT game_id,team,player_id,situation,toi_seconds,source_id,source_row FROM skaters "
                              f"WHERE game_id IN ({sql}) ORDER BY game_id,team,player_id,situation,source_row",ids):
            game_id,t,p,key,*values=row
            if key in SITUATIONS:
                by_game[game_id][t,p][key].append(list(values))
        for row in db.execute(f"SELECT game_id,team,event_sog,skater_sog FROM team_games WHERE game_id IN ({sql})",ids):
            game_id,t,a,b=row
            team[game_id][t]=(integer(a),integer(b))
        for game_id,n,s,g in db.execute(f"""SELECT game_id,count(*),sum(sog),sum(goals) FROM shots
                WHERE game_id IN ({sql}) AND period BETWEEN 1 AND 3 AND (player_id IS NULL OR player_id<=0)
                GROUP BY game_id""",ids):
            event[game_id]=[int(n),int(s or 0),int(g or 0)]
    return by_game,team,event
