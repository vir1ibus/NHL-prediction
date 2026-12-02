from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from math import isfinite
from operator import index
from pathlib import Path

import numpy as np
from scipy.special import pdtr

from ice_engine.core.files import digest, read_json
from ice_engine.core.state import inside
from ice_engine.individual import lineup as flex_mixture
from ice_engine.individual.law import Joint, Side, logpmf
from ice_engine.team.compatibility import individual
from ice_engine.team.law import TeamLaw, forecast_law

from . import contract as c
from .index import CLOCK, DEPENDENCIES, SOURCE_PARTS, VerifiedFiles
from ice_engine.team.parent import check

SOG, GOALS = c.SOG, c.GOALS


class InvalidArgument(ValueError):
    pass


def counts(values, length):
    try:
        out = tuple(index(x) if not isinstance(x,(bool,np.bool_)) else -1 for x in values)
    except (TypeError, OverflowError) as error:
        raise InvalidArgument("Expected nonnegative integer coordinates") from error
    if len(out) != length or any(x < 0 for x in out):
        raise InvalidArgument("Wrong coordinate count, noninteger or negative input")
    return out


def result(status, value=None, reason=None):
    return dict(status=status,log_probability=value,reason=reason)


def log_result(compute):
    try:
        value = float(compute())
    except InvalidArgument as error:
        return result("INVALID_ARGUMENT",reason=str(error))
    except (ValueError, ArithmeticError, TypeError) as error:
        return result("NUMERICAL_ERROR",reason=str(error))
    if value == -np.inf:
        return result("ZERO_PROBABILITY",value,"STRUCTURAL_ZERO")
    if not isfinite(value) or value > 1e-9:
        return result("NUMERICAL_ERROR",reason="Invalid log probability")
    return result("OK",value)


def baseline_law(source, row, keys):
    if source == c.BASE:
        return TeamLaw.from_means(*map(list,zip(*(side["b0_team"][:2] for side in row["teams"]),strict=True)))
    sides = []
    for team in row["teams"]:
        shots = np.array([[*[p[2] for p in team["players"]],*[r[1] for r in team["residuals"]]]])
        pi = np.array([[*[p[3] for p in team["players"]],*[r[2] for r in team["residuals"]]]])
        totals = team["b0_bu"]
        check(abs(shots.sum()-totals[0])<c.EXACT and abs((shots*pi).sum()-totals[0]*totals[1])<c.EXACT,
              "T8_BOTTOM_UP_ACCEPTED_PARAMETERS_INCONSISTENT")
        sides.append(Side(np.array([1.]),shots,shots*pi,np.array([[0,0]]),np.array([0])))
    return Joint(keys,[sides],[1.])


@dataclass(frozen=True)
class Marginal:
    compute: object

    def at(self,n):
        x, = counts((n,),1)
        p, f = self.compute(x)
        if not all(isfinite(v) for v in (p,f)) or not 0<=p<=f+1e-12 or not 0<=f<=1+1e-12:
            raise ArithmeticError("Invalid marginal PMF or CDF")
        return dict(pmf=float(p),cdf=float(min(1,f)))


class FrozenLaw:
    def __init__(self, source, law, record, coordinate=None):
        self.source,self.law,self.record = source,law,record
        self.available = c.capabilities(source)
        self.coordinate = coordinate
        self.key = record["forecast_sha256"]
        self.keys = [list(v["named"])+list(v["residuals"]) for v in coordinate["sides"]] if coordinate else None

    def describe_law(self):
        representations = {c.P0:"THREE_COMMON_MATCH_BRANCHES",c.BOTTOM:"DISJOINT_POISSON_NODES",
                           c.B0_PLAYER:"SEPARATE_NAMED_PLAYER_MARGINALS"}
        return dict(source_id=self.source,source_version=self.record["source_version"],forecast_sha256=self.key,
                    coordinate_set_id=self.coordinate["id"] if self.coordinate else None,
                    orientation=["HOME","AWAY"], units=dict(SOG="count",G="count",T="seconds"),
                    representation=representations.get(self.source,"FINITE_TEAM_POISSON_BINOMIAL"),
                    provenance=self.record, capabilities=self.available,
                    tail="Unbounded analytic Poisson support where intensity is positive; log queries use all components",
                    hidden_space=self.source)

    diagnostics = describe_law

    def log_volume(self,target,n_home,n_away):
        if target not in (SOG,GOALS):
            return result("INVALID_ARGUMENT",reason="Unknown volume target")
        if not self.available["volume_SOG"]:
            return result("UNSUPPORTED_CAPABILITY",reason="Volume is not a personal control operation")
        return log_result(lambda: self.volume(target,*counts((n_home,n_away),2)))

    def volume(self,target,h,a):
        if isinstance(self.law,TeamLaw):
            fn = self.law.log_pT_N if target==SOG else self.law.log_pT_G
        else:
            fn = self.law.log_p0_N if target==SOG else self.law.log_p0_G
        return fn(h,a)

    def _compute_joint_log(self, n_home, n_away, g_home, g_away):
        h,a,e,f = counts((n_home,n_away,g_home,g_away),4)
        if e>h or f>a:
            return -np.inf
        if isinstance(self.law,TeamLaw):
            return self.law.log_joint(h,a,e,f)
        if self.source==c.P0:
            return flex_mixture.log_probability_sum(
                [part.law.log_team_sg((h,a),(e,f)) for part in self.law.parts],self.law.mass)
        return self.law.log_team_sg((h,a),(e,f))

    def log_joint_team_sg(self,n_home,n_away,g_home,g_away):
        if not self.available["joint_team_SG"]:
            return result("UNSUPPORTED_CAPABILITY")
        compute = partial(self._compute_joint_log, n_home, n_away, g_home, g_away)
        return log_result(compute)

    def vector(self,values):
        try:
            pair = tuple(values)
        except TypeError as error:
            raise InvalidArgument("Pass two ordered coordinate vectors") from error
        if len(pair) != 2:
            raise InvalidArgument("Pass two ordered coordinate vectors")
        return tuple(counts(v,len(k)) for k,v in zip(self.keys,pair,strict=True))

    def log_full_sog(self,s_vector,coordinate_set_id):
        if not self.available["full_SOG"]:
            return result("UNSUPPORTED_CAPABILITY")
        if coordinate_set_id != self.coordinate["id"]:
            return result("INVALID_ARGUMENT",reason="Wrong ordered coordinate set")
        return log_result(lambda: self.law.log_full(self.vector(s_vector)))

    def condition(self,n_pair):
        try:
            n = counts(n_pair,2)
        except InvalidArgument as error:
            return None,result("INVALID_ARGUMENT",reason=str(error))
        vol = self.log_volume(SOG,*n)
        if vol["status"]=="ZERO_PROBABILITY":
            return n,result("UNDEFINED_CONDITIONAL",reason="The conditioning volume has zero mass")
        return n,vol

    def log_allocation_sog(self,s_vector,n_pair):
        if not self.available["allocation_SOG"]:
            return result("UNSUPPORTED_CAPABILITY")
        try:
            s = self.vector(s_vector)
            n = counts(n_pair,2)
        except InvalidArgument as error:
            return result("INVALID_ARGUMENT",reason=str(error))
        _, vol = self.condition(n)
        if vol["status"]!="OK":
            return vol
        if tuple(sum(v) for v in s) != n:
            return result("ZERO_PROBABILITY",-np.inf,"SUM_NOT_EQUAL_TO_CONDITION")
        return log_result(lambda: self.law.log_K0(s,n))

    def marginal(self,target,side,coordinate_id=None):
        if target not in (SOG,GOALS) or side not in ("HOME","AWAY"):
            return dict(status="INVALID_ARGUMENT")
        ix = ("HOME","AWAY").index(side)
        cap = "team_marginal" if coordinate_id is None else "personal_marginal"
        if not self.available[cap]:
            return dict(status="UNSUPPORTED_CAPABILITY")
        if coordinate_id is not None and (isinstance(coordinate_id,bool) or coordinate_id not in self.keys[ix]
                                          or self.source==c.B0_PLAYER and not isinstance(coordinate_id,int)):
            return dict(status="INVALID_ARGUMENT")
        if self.source==c.P0:
            fn = lambda n: self.law.marginal(ix,coordinate_id,n,"S" if target==SOG else "G")
        elif isinstance(self.law,TeamLaw):
            lam = self.law.intensities(target)[:,ix]
            w = self.law.weights
            fn = lambda n:(w@np.exp(logpmf(n,lam)),w@pdtr(n,lam))
        else:
            x,w = self.law.marginals(ix,"S" if target==SOG else "G",coordinate_id is None)
            lam = x[:,0 if coordinate_id is None else self.keys[ix].index(coordinate_id)]
            fn = lambda n:(w@np.exp(logpmf(n,lam)),w@pdtr(n,lam))
        return dict(status="OK",law=Marginal(fn))

    def sample(self,rng,size):
        if not self.available["joint_sample"]:
            return dict(status="UNSUPPORTED_CAPABILITY")
        try:
            size, = counts((size,),1)
        except InvalidArgument as error:
            return dict(status="INVALID_ARGUMENT",reason=str(error))
        values = self.law.sample(rng,size).tolist() if isinstance(self.law,TeamLaw) else [
            self.law.sample(rng) for _ in range(size)]
        return dict(status="OK",sample=values,source_id=self.source)

    def sample_coordinate(self,side,coordinate_id,rng,size):
        if self.source!=c.B0_PLAYER:
            return dict(status="UNSUPPORTED_CAPABILITY")
        view=self.marginal(SOG,side,coordinate_id)
        if view["status"]!="OK":
            return dict(status="INVALID_ARGUMENT")
        try:
            size,=counts((size,),1)
        except InvalidArgument as error:
            return dict(status="INVALID_ARGUMENT",reason=str(error))
        i=("HOME","AWAY").index(side)
        j=self.keys[i].index(coordinate_id)
        single=self.law.groups[0][i]
        lam=float(single.shots[0,j])
        count=rng.poisson(lam,size)
        pi=float(single.goals[0,j])/lam if lam else 0.
        goals=rng.binomial(count,pi)
        return dict(status="OK",sample=np.column_stack((count,goals)).tolist())

    def hidden_details(self,h):
        branch = h["branch"]
        names = flex_mixture.BRANCHES
        part = self.law.parts[names.index(branch)]
        if branch == names[0]:
            group,indices = h["state"]
            return [dict(index=int(k),R_B=side.handles[k].tolist(),exposure_sign=int(side.signs[k]),
                         rates=side.shots[k].tolist(),pi=np.divide(side.goals[k],side.shots[k],
                         out=np.zeros_like(side.shots[k]),where=side.shots[k]>0).tolist())
                    for side,k in zip(part.law.groups[group],indices,strict=True)]
        return [dict(index=int(k),budget=int(side.budget[k]),quotas=side.quotas[k].tolist(),
                     exposure_seconds=float(side.exposure[k]),role_shots=side.shots[k].tolist(),role_pi=side.pi.tolist(),
                     rare_shots=side.rare_shots.tolist(),rare_pi=side.rare_pi.tolist())
                for side,k in zip(part.sides,h["state"],strict=True)]

    def conditional_hidden_sog(self,n_pair,rng,size):
        if self.source!=c.P0:
            return dict(status="UNSUPPORTED_CAPABILITY")
        try:
            size, = counts((size,),1)
        except InvalidArgument as error:
            return dict(status="INVALID_ARGUMENT",reason=str(error))
        n,q = self.condition(n_pair)
        if q["status"]!="OK":
            return q
        tokens=[]
        for _ in range(size):
            h = self.law.sample_hidden_given_N(n,rng)
            if h is None:
                return result("NUMERICAL_ERROR",reason="Missing hidden state for positive volume")
            token = dict(source_id=self.source,owner=self.key,n=n,state=h,component_details=self.hidden_details(h))
            tokens.append(token|dict(checksum=digest(token)))
        return dict(status="OK",hidden=tokens,posterior=self.law.branch_posterior(n).tolist())

    def conditional_allocation_sog(self,n_pair,hidden,rng):
        if self.source!=c.P0:
            return dict(status="UNSUPPORTED_CAPABILITY")
        try:
            n = counts(n_pair,2)
        except InvalidArgument as error:
            return dict(status="INVALID_ARGUMENT",reason=str(error))
        if (not isinstance(hidden,dict) or hidden.get("source_id")!=self.source or hidden.get("owner")!=self.key
                or hidden.get("n") not in (n,list(n)) or hidden.get("checksum") != digest({k:v for k,v in hidden.items() if k!="checksum"})):
            return dict(status="INVALID_ARGUMENT",reason="Wrong source, match, condition or hidden checksum")
        _, q = self.condition(n)
        if q["status"]!="OK":
            return q
        value = self.law.sample_allocation_given_N_and_hidden(n,hidden["state"],rng)
        return dict(status="OK",sample=value,component_details=hidden["component_details"])

    def conditional_hidden_goals(self,*args):
        return dict(status="NOT_IMPLEMENTED",reason="Goal-conditioned latent and allocation law requires a separate release")

    conditional_allocation_goals = conditional_hidden_goals


class Archive:
    def __init__(self,project,manifest):
        self.project = Path(project).resolve()
        self.manifest = manifest
        check(manifest["schema"]==c.FORMAT and manifest["scope"]==c.SCOPE and
              all(manifest["versions"][k]==v for k,v in c.VERSIONS.items()),"T8_ARCHIVE_VERSION_INCOMPATIBLE")
        check(manifest["archive_version"] == digest(manifest["logical_identity"]), "T8_ARCHIVE_IDENTITY_CHANGED")
        self.files = VerifiedFiles(self.project,manifest["objects"])
        self.records = {r["source_id"]:r for r in manifest["sources"]}
        self.cache = OrderedDict()
        self.loads = 0

    def list_games(self,split):
        check(split in c.FORECAST_SPLITS,"T8_READ_CLOSED_SPLIT")
        return tuple(int(g) for g,(d,s) in sorted(self.manifest["games"].items(),key=lambda r:(r[1][0],int(r[0]))) if s==split)

    def list_sources(self):
        return self.manifest["sources"]

    def capabilities(self,source_id):
        return dict(self.records[source_id]["capabilities"])

    def address(self,game_id):
        gid, = counts((game_id,),1)
        date, split = self.manifest["games"][str(gid)]
        check(split in c.FORECAST_SPLITS,"T8_CLOSED_MATCH")
        return date,gid,self.manifest["months"][date[:7]]

    def pregame(self,game_id):
        day,gid,month = self.address(game_id)
        return self.files.packed_row(month["forecast"],"pregame",day,gid)

    def coordinates(self,game_id):
        day,gid,month = self.address(game_id)
        return self.files.packed_row(month["forecast"],"coordinates",day,gid)

    def read_documents(self,game_id,source_id):
        a = self.pregame(game_id)
        _,_,plan = self.address(game_id)
        pieces = {k:self.files.packed_row(plan["parents"][k],DEPENDENCIES[k],a["game_date"],a["game_id"],a["rows"][k])
                  for k in SOURCE_PARTS[source_id]}
        return a,pieces

    def load(self,game_id,source_id,source_version):
        reg = self.records[source_id]
        check(reg["status"]!="NOT_BUILT" and source_version==reg["source_version"],"T8_SOURCE_NOT_BUILT_OR_VERSION_CHANGED")
        day,gid,plan = self.address(game_id)
        key = gid,source_id,source_version
        if key in self.cache:
            for k in SOURCE_PARTS[source_id]:
                self.files.get(plan["parents"][k])
            self.files.get(plan["forecast"])
            self.cache.move_to_end(key)
            return self.cache[key]
        a,d = self.read_documents(gid,source_id)
        m = c.MIX if source_id in (c.REG,c.IND) else c.BOTTOM if source_id==c.B0_PLAYER else source_id
        rec = a["sources"][m]
        coord = self.coordinates(gid) if m in (c.P0,c.BOTTOM) else None
        if source_id==c.P0:
            law = individual(d["baseline"],d["component"],[d[k] for k in CLOCK],d["reserve"],d["flex"])
            keys = [list(x["named"])+list(x["residuals"]) for x in coord["sides"]]
            check(law.keys==keys and np.allclose(law.mass,c.BRANCH_MASS,rtol=0,atol=1e-15),
                  "T8_LOADED_P0_COORDINATES_OR_BRANCH_CHANGED")
        elif m==c.MIX:
            t = d["team"]
            kernel = self.files.kernel(plan["parents"]["team"],t["kernel_sha256"])
            check(t["degree"]==kernel["degree"]==49 and kernel["sigma"]==t["sigma"]
                  and t["components"]==len(kernel["weights"]), "T8_LOADED_TEAM_KERNEL_CHANGED")
            law = forecast_law(t,source_id,kernel)
        else:
            keys = [list(x["named"])+list(x["residuals"]) for x in coord["sides"]] if coord else None
            law = baseline_law(source_id,d["baseline"],keys)
        check(rec["forecast_sha256"] == digest({k:v for k,v in rec.items() if k!="forecast_sha256"}),
              "T8_FORECAST_RECORD_HASH_CHANGED")
        wrapped = FrozenLaw(source_id,law,rec|dict(adapter_version=self.manifest["versions"]["adapter"]),coord)
        self.cache[key] = wrapped
        self.loads += 1
        if len(self.cache)>12:
            self.cache.popitem(last=False)
        return wrapped

    def observation(self,game_id,observation_version):
        check(observation_version == self.manifest["observation_version"],"T8_OBSERVATION_VERSION_MISMATCH")
        day,gid,month = self.address(game_id)
        return self.files.packed_row(month["observations"],"observation",day,gid)

    def likelihood(self,game_id,observation_version):
        check(observation_version == self.manifest["observation_version"],"T8_OBSERVATION_VERSION_MISMATCH")
        day,gid,month = self.address(game_id)
        return self.files.packed_row(month["observations"],"likelihood",day,gid)


def open_archive(project,archive_manifest):
    return Archive(project,read_json(inside(Path(project).resolve(),archive_manifest)))
