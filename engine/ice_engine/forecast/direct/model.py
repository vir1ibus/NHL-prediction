from functools import partial
from math import isfinite

import numpy as np
import sklearn
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from threadpoolctl import threadpool_limits

from ice_engine.baselines.storage import packed
from ice_engine.core.files import digest
from ice_engine.forecast.direct import contract as c
from ice_engine.forecast.direct.inputs import SOG
from ice_engine.recovery.store import Writer, descriptor
from ice_engine.team.parent import check
from ice_engine.team.partitions import PACK, documents, path_of, unit

POINTS=("CRPS","PERSONAL_NLL","MAE_MODE","MAE_MEDIAN","MAE_MEAN","MODE_EXACT","BIAS","P_ZERO","OBSERVED_ZERO",
        "BRIER_GE_1","BRIER_GE_2","BRIER_GE_3",
        *(f"{v}_{n}" for n in (50,80,95) for v in ("COVERAGE","WIDTH","IS")))
TREE_FIELDS=("value","feature_idx","num_threshold","missing_go_to_left","left","right","is_leaf")


class Geometric:
    def __init__(self,prob,q):
        self.p=np.asarray(prob,dtype=float).reshape(-1,4)
        self.q=float(q)
        self.r=1-self.q
        check(np.all(np.isfinite(self.p)) and np.all(self.p>0.) and
              np.allclose(self.p.sum(axis=1),1.,atol=2e-14,rtol=0.) and 0<q<1,"DIRECT_INVALID_DIRECT_PROBABILITY")
        self.log_r=np.log1p(-self.q)

    def pmf(self,cap):
        p=self.p
        if cap<3:
            return p[:,:cap+1].T.copy()
        return np.column_stack([p[:,:3],p[:,3,None]*self.q*self.r**np.arange(cap-2)]).T

    def quantile(self,alpha):
        cdf=self.p[:,:3].cumsum(axis=1)
        lower=(cdf>=alpha).argmax(axis=1)
        upper=2+np.ceil(np.log((1-alpha)/self.p[:,3])/self.log_r).astype(int)
        return np.where(cdf[:,2]>=alpha,lower,np.maximum(3,upper))

    def scores(self,y):
        y=np.asarray(y,dtype=int)
        check(y.shape==(len(self.p),) and np.all(y>=0),"DIRECT_BAD_COUNT_TARGET")
        p=self.p
        survivor=p[:,1:][:,::-1].cumsum(axis=1)[:,::-1]
        brier=(survivor-(y[:,None]>=np.arange(1,4)))**2
        excess=np.maximum(y-3,0)
        h=p[:,3]
        append=h*h*self.r**2/(1-self.r**2)+2*h*self.r*np.expm1(excess*self.log_r)/self.q+excess
        log_likelihood=np.log(p[np.arange(len(y)),np.minimum(y,3)])
        log_likelihood+=np.where(y>=3,np.log(self.q)+excess*self.log_r,0.)
        mode=np.column_stack([p[:,:3],h*self.q]).argmax(axis=1)
        median=self.quantile(.5)
        mean=p[:,1]+2*p[:,2]+h*(3+self.r/self.q)
        out=dict(CRPS=brier.sum(axis=1)+append,PERSONAL_NLL=-log_likelihood,
                 MAE_MODE=abs(mode-y),MAE_MEDIAN=abs(median-y),MAE_MEAN=abs(mean-y),
                 MODE_EXACT=(mode==y),BIAS=mean-y,P_ZERO=p[:,0],OBSERVED_ZERO=(y==0))
        for j in range(3):
            out[f"BRIER_GE_{j+1}"]=brier[:,j]
        for pct in (50,80,95):
            tail=(1-pct/100)/2
            a,b=self.quantile(tail),self.quantile(1-tail)
            out[f"COVERAGE_{pct}"]=(a<=y)&(y<=b)
            out[f"WIDTH_{pct}"]=b-a
            out[f"IS_{pct}"]=b-a+(np.maximum(a-y,0)+np.maximum(y-b,0))/tail
        return out,survivor


def serialize(model):
    trees=[]
    for phase in model._predictors:
        nodes=[]
        for tree in phase:
            check(not tree.nodes["is_categorical"].any(),"DIRECT_UNEXPECTED_CATEGORICAL_FEATURE")
            arr=tree.nodes[list(TREE_FIELDS)].tolist()
            nodes.append([[v if not isinstance(v,float) or isfinite(v) else str(v) for v in record] for record in arr])
        trees.append(nodes)
    return dict(schema="hgb_numeric_tree_1",features=list(c.FEATURES),initial=model._baseline_prediction.ravel().tolist(),
                classes=model.classes_.tolist(),trees=trees,sklearn=sklearn.__version__)


class Predictor:
    def __init__(self,artifact):
        check(artifact["features"]==list(c.FEATURES) and artifact["classes"]==[0,1,2,3] and
              artifact["sklearn"]==sklearn.__version__ and artifact["schema"]=="hgb_numeric_tree_1",
              "DIRECT_INCOMPATIBLE_LOCAL_TREE_SCHEMA")
        self.base=artifact["initial"]
        self.trees=[]
        for phase in artifact["trees"]:
            bank=[]
            for tree in phase:
                nodes=np.zeros(len(tree),dtype=PREDICTOR_RECORD_DTYPE)
                for k,values in zip(TREE_FIELDS,zip(*tree,strict=True),strict=True):
                    nodes[k]=values
                checks=nodes[~nodes["is_leaf"].astype(bool)]
                check(np.all(checks["left"]<len(nodes)) and np.all(checks["right"]<len(nodes)) and
                      np.all(checks["feature_idx"]<len(c.FEATURES)),"DIRECT_BAD_TREE_NODE")
                bank.append(TreePredictor(nodes,np.zeros((0,8),dtype=np.uint32),np.zeros((0,8),dtype=np.uint32)))
            self.trees.append(bank)

    def predict(self,x):
        data=np.ascontiguousarray(x,dtype=float).reshape(-1,len(c.FEATURES))
        logits=np.broadcast_to(self.base,(len(data),4)).copy()
        for phase in self.trees:
            for j,tree in enumerate(phase):
                logits[:,j]+=tree.predict(data,np.zeros((0,8),dtype=np.uint32),np.zeros(data.shape[1],dtype=np.uint32),1)
        return softmax(logits,axis=1)


def training_rows(run, earlier, outcomes, cohort):
    feature_rows,shot_counts,keys,sizes=[],[],[],[]
    for month, p in earlier.items():
        for feature_record,outcome_record in zip(documents(path_of(run,p),"features"),documents(path_of(run,outcomes[month]),"labels"),strict=True):
            check(feature_record["game_id"]==outcome_record["game_id"],"DIRECT_TRAINING_JOIN_CHANGED")
            facts=outcome_record["groups"][SOG][cohort]
            if not facts:
                continue
            index={(side,k):v for side,k,v in feature_record["features"]}
            sizes.append(len(facts))
            for i,k,count in facts:
                feature_rows.append(index[i,k])
                shot_counts.append(count)
            keys.append([outcome_record["game_id"],outcome_record["date"],len(facts),outcome_record["hashes"][SOG][cohort],feature_record["feature_sha256"]])
    matches=len(keys)
    check(matches>0,"DIRECT_EMPTY_TRAINING_COHORT")
    mean=len(shot_counts)/matches
    weights=np.repeat(mean/np.asarray(sizes),sizes)
    return np.asarray(feature_rows,dtype=float),np.asarray(shot_counts,dtype=int),weights,[r+[mean/r[2]] for r in keys]


def _train_model(run, previous, outcomes, cohort, year, variant, path,spec):
    x,y,w,keys=training_rows(run,previous,outcomes,cohort)
    check(all(v[1]<f"{year}-08-01" for v in keys),"DIRECT_FIT_AFTER_PREVIOUS_SEASON")
    classes=np.minimum(y,3)
    check(set(classes)=={0,1,2,3},"DIRECT_MISSING_TRAINING_CLASS")
    excess=(y>=3)
    mean_excess=np.average(y[excess]-3,weights=w[excess])
    q=float(1/(1+mean_excess)) if mean_excess else .5
    model=HistGradientBoostingClassifier(**c.TRAINER)
    with threadpool_limits(limits=1):
        model.fit(x,classes,sample_weight=w)
        saved=serialize(model)
        probe=x[:48]
        p=Predictor(saved).predict(probe)
        error=float(np.max(np.abs(p-model.predict_proba(probe))))
    check(error<=1e-13,"DIRECT_TREE_EXPORT_CHANGED_PROBABILITIES")
    receipt=dict(season=year,training_season=year-1,variant=variant,cohort=cohort,tree=saved,q=q,
                 q_status="ESTIMATED" if mean_excess else "ZERO_EXCESS_FIXED_RESERVE",rows=keys,
                 rows_sha256=digest(keys),coordinate_count=len(y),game_count=len(keys),
                 min_day=keys[0][1],max_day=keys[-1][1],classes=np.bincount(classes).tolist(),
                 probe_error=error)
    with Writer(path,spec,{"fit":PACK}) as out:
        packed(out,"fit",(f"{year}-08-01",0),receipt)
        out.finish(dict(cases={str(year):1},new_fits=1))
    run.s["direct_fit_calls"]+=1


def fit(run, year, variant, previous, outcomes):
    cohort=c.TRAINING[variant]
    spec=descriptor("direct_season_fit",stage=c.STAGE,season=year,train_season=year-1,cohort=cohort,
                    features=[p.sha256 for p in previous.values()],labels=[p.sha256 for p in outcomes.values()],
                    seal=run.parents["protocol"]["sha256"],sklearn=sklearn.__version__,code=run.version("direct"))
    train = partial(_train_model, run, previous, outcomes, cohort, year, variant)

    reference=unit(run,spec,train)
    return reference,next(documents(path_of(run,reference),"fit"))
