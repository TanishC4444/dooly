"""Optional CPU full-model residual RF. Train/load by baseline identity, never by operation signature."""
import collections
import json
import math
import pickle
import statistics
from pathlib import Path
from doolyprof.calibration.records import digest, deployment_key, init_schema, load_residuals, phase, positive, validate_scheduler


def features(measurement, predicted_ms):
    s = validate_scheduler(measurement['scheduler']); pre, dec = s['prefill'], s['decode']
    mean = statistics.mean(dec) if dec else 0
    return [math.log1p(s['total_tokens']), math.log1p(sum(v[0] for v in pre)), len(pre), len(dec),
        math.log1p(mean), statistics.pstdev(dec)/mean if mean else 0,
        math.log1p(sum(v[1] for v in pre)), math.log(positive(predicted_ms)),
        math.log1p(measurement['physical_rows']), float(measurement['graph_eligible'])]



def shrink_log_ratio(value, policy):
    """Soft threshold weak corrections, then shrink; never change their sign."""
    value=max(-math.log(4),min(math.log(4),float(value)))
    return policy['alpha'] * math.copysign(max(0.,abs(value)-policy['deadband']),value)


def select_correction_policy(observations):
    """Select only on workload-held-out training predictions, one vote per state.

    Each observation is (state, baseline_ms, actual_ms, held_out_log_ratio).
    Unsupported predictions have log ratio zero. Minimize mean added error
    subject to no more than 0.01 percentage point extra validation MAPE.
    This is empirical regression control, not a per-step safety guarantee.
    """
    if not observations:
        raise ValueError('Need held-out calibration predictions')
    def score(alpha,deadband):
        errors=collections.defaultdict(list); bases={}
        for state,b,a,z in observations:
            b=positive(b);a=positive(a)
            p=b*math.exp(shrink_log_ratio(z,dict(alpha=alpha,deadband=deadband)))
            errors[state].append(abs(p-a)/a);bases[state]=abs(b-a)/a
        e={k:statistics.mean(v) for k,v in errors.items()}
        delta=[e[k]-bases[k] for k in e]
        return dict(alpha=alpha,deadband=deadband,mape=100*statistics.mean(e.values()),
                    regressions=sum(d>1e-12 for d in delta),material_regressions=sum(d>.005 for d in delta),
                    added_error=100*statistics.mean(max(d,0) for d in delta))
    trials=[score(a,d) for a in (0.,.25,.5,.75,1.) for d in (0.,.0005,.001,.0025,.005,.01,.02)]
    old=next(t for t in trials if t['alpha']==1. and t['deadband']==0.)
    admissible=[t for t in trials if t['mape']<=old['mape']+.01+1e-12]
    selected=min(admissible,key=lambda t:(t['added_error'],t['regressions'],t['mape'],-t['alpha'],t['deadband']))
    baseline=score(0.,0.)['mape']
    gain=max(0.,baseline-old['mape'])
    # Preserve high-signal phases. Only trade a small amount of mean error
    # for fewer regressions when harmful corrections are material relative
    # to the phase's held-out gain. This decision never reads test labels.
    risk_triggered=old['added_error']>.25*gain
    if not risk_triggered:selected=old
    return dict(alpha=selected['alpha'],deadband=selected['deadband']),dict(
        selected=selected,unselective=old,baseline_mape=baseline,risk_triggered=risk_triggered,
        risk_to_gain_trigger=.25,max_extra_mape_points=.01,states=len({v[0] for v in observations}),
        objective='Minimum mean positive added error, at most 0.01 percentage point extra held-out MAPE',trials=trials)

def fit_cached(con, baseline_id, cache_dir, *, trees=600):
    """Hold out exact states grouped by workload; deploy only phases that beat the base in CV.

    Unseen sizes outside the validated range fall back to the padded simulator.
    This is a reusable pipeline, not the fixed experiment's 0.82% trained artifact.
    """
    import numpy as np
    import sklearn
    from sklearn.ensemble import RandomForestRegressor
    settings = dict(trees=trees, depth=[4,8,16], leaf=[1,2,4], algorithm_version=3,selection="training-workload-CV-risk-soft-threshold-shrink-v2",validation_support="fold-training-feature-bounds",sklearn_version=sklearn.__version__,numpy_version=np.__version__)
    init_schema(con)
    identities=[tuple(row) for row in con.execute('SELECT measurement_id,predicted_ms,residual_ms,log_ratio FROM full_model_residuals WHERE baseline_id=? ORDER BY measurement_id',(baseline_id,))]
    if not identities:raise ValueError('No residuals for this exact padded baseline')
    key=digest(dict(baseline_id=baseline_id,data=identities,settings=settings))
    path=Path(cache_dir)/f'full-model-rf-{key}.pkl'
    if path.exists():
        with path.open('rb') as f:artifact=pickle.load(f)
        if artifact['training_key']!=key or artifact['baseline_id']!=baseline_id:raise ValueError('RF cache identity mismatch')
        return artifact,path
    rows = load_residuals(con, baseline_id)
    if not rows:
        raise ValueError('No residuals for this exact padded baseline')
    if len({deployment_key(r['measurement']['deployment']) for r in rows}) != 1:
        raise ValueError('Cannot pool incompatible deployments')
    # Repeats of a state are one median label. Retain every associated workload
    # so a shared background/decode state cannot cross a validation boundary.
    groups = collections.defaultdict(list)
    for r in rows:
        m = r['measurement']; groups[(digest(m['scheduler']), m['physical_rows'], m['graph_eligible'])].append(r)
    merged = []
    for rs in groups.values():
        r = dict(rs[0]); r['log_ratio'] = statistics.median(v['log_ratio'] for v in rs)
        r['actual_ms'] = statistics.median(v['measurement']['actual_ms'] for v in rs)
        r['workloads'] = sorted({v['measurement']['workload'] for v in rs}); merged.append(r)
    models = {}; reports = {}; coverage = {}; feature_bounds = {}; correction_policy = {}
    for kind in ('prefill','mixed','decode'):
        rs = [r for r in merged if phase(r['measurement']['scheduler']) == kind]
        workloads = sorted({w for r in rs for w in r['workloads']})
        if len(workloads) < 3 or len(rs) < 8:
            reports[kind] = dict(enabled=False, reason='Need >=3 workloads and >=8 independent scheduler states'); continue
        # Each fold excludes every training state that also belongs to a held-out workload.
        folds = []
        for fold in range(min(4,len(workloads))):
            held = set(workloads[fold::min(4,len(workloads))])
            va = [i for i,r in enumerate(rs) if set(r['workloads']) & held]
            tr = [i for i,r in enumerate(rs) if not set(r['workloads']) & held]
            if len(tr)>=4 and va: folds.append((tr,va))
        if len(folds)<2:
            reports[kind] = dict(enabled=False, reason='Insufficient disjoint workload/state coverage'); continue
        X = np.asarray([features(r['measurement'],r['predicted_ms']) for r in rs]); y=np.asarray([r['log_ratio'] for r in rs])
        actual=np.asarray([r['actual_ms'] for r in rs]); base=np.asarray([r['predicted_ms'] for r in rs])
        trials=[]
        for depth in settings['depth']:
            for leaf in settings['leaf']:
                errors=collections.defaultdict(list); base_errors={}; supported=set(); applications=0; observations=0; held_out=[]
                for tr,va in folds:
                    est=RandomForestRegressor(n_estimators=trees,max_depth=depth,min_samples_leaf=leaf,n_jobs=1,random_state=42)
                    est.fit(X[tr],y[tr])
                    inside=np.all((X[va]>=X[tr].min(axis=0)-1e-12)&(X[va]<=X[tr].max(axis=0)+1e-12),axis=1)
                    p=base[va].copy()
                    if inside.any():p[inside]=base[np.asarray(va)[inside]]*np.exp(np.clip(est.predict(X[va][inside]),-math.log(4),math.log(4)))
                    for position,i in enumerate(va):
                        errors[i].append(abs(p[position]-actual[i])/actual[i])
                        base_errors[i]=abs(base[i]-actual[i])/actual[i]
                        held_out.append((i,float(base[i]),float(actual[i]),float(np.clip(math.log(p[position]/base[i]),-math.log(4),math.log(4)))))
                        if inside[position]:supported.add(i)
                    applications+=int(inside.sum());observations+=len(va)
                # Shared states may be held out in multiple workload folds. Give
                # each state one vote, and evaluate the same fallback used at inference.
                score=float(np.mean([np.mean(v) for v in errors.values()]))
                base_score=float(np.mean(list(base_errors.values())))
                sizes=[rs[i]['measurement']['scheduler']['total_tokens'] for i in supported]
                trials.append((score,depth,leaf,base_score,sizes,len(supported),applications/max(observations,1),held_out))
        score,depth,leaf,base_score,sizes,supported_states,applied_fraction,held_out=min(trials,key=lambda v:v[0])
        if score>=base_score or supported_states<4:
            reports[kind]=dict(enabled=False,validation_mape=100*score,baseline_mape=100*base_score,
                validated_correction_states=supported_states,validation_applied_fraction=applied_fraction,
                reason='No validation improvement' if score>=base_score else 'Need >=4 supported held-out states');continue
        est=RandomForestRegressor(n_estimators=trees,max_depth=depth,min_samples_leaf=leaf,n_jobs=1,random_state=42).fit(X,y)
        correction_policy[kind],selection_report=select_correction_policy(held_out)
        models[kind]=est; coverage[kind]=[min(sizes),max(sizes)]
        feature_bounds[kind]=dict(low=X.min(axis=0).tolist(),high=X.max(axis=0).tolist())
        reports[kind]=dict(enabled=True,states=len(rs),workloads=len(workloads),validation_mape=100*score,
            baseline_mape=100*base_score,depth=depth,leaf=leaf,
            validated_correction_states=supported_states,validation_applied_fraction=applied_fraction,
            selectivity=selection_report)
    artifact=dict(schema_version=1,training_key=key,baseline_id=baseline_id,models=models,coverage=coverage,
        validation=reports,settings=settings,feature_bounds=feature_bounds,correction_policy=correction_policy,
        padding_policy=dict(capture_sizes=rows[0]['measurement']['capture_sizes'],operation_keys=rows[0]['measurement']['deployment']['padding_operation_keys']),scope='Phase-specific workload-held-out validation; no cross-deployment or out-of-range accuracy claim')
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:pickle.dump(artifact,f)
    temp.replace(path)
    path.with_suffix('.json').write_text(json.dumps({k:v for k,v in artifact.items() if k!='models'},indent=2)+'\n')
    return artifact,path


def correct(artifact, baseline_id, measurement, predicted_ms, *, allow_extrapolation=False):
    """CPU correction, with strict support bounds by default.

    allow_extrapolation=True applies the frozen learned ratio outside those
    data bounds. Padding and baseline identity checks still apply, and phases
    without a validated fitted model still fall back. This opt-in mode does
    not establish accuracy for arbitrary unseen sizes or deployments.
    """
    if type(allow_extrapolation) is not bool:
        raise ValueError('allow_extrapolation must be an explicit boolean')
    if artifact['baseline_id'] != baseline_id:
        raise ValueError('RF baseline changed; recompute residuals and retrain')
    s=validate_scheduler(measurement['scheduler'])
    if type(measurement['graph_eligible']) is not bool or type(measurement['physical_rows']) is not int:
        raise ValueError('Need actual dispatcher eligibility and integer physical rows')
    from doolysim.core.padding_policy import PaddingPolicy
    policy=PaddingPolicy(tuple(artifact['padding_policy']['capture_sizes']),tuple(artifact['padding_policy']['operation_keys']))
    if policy.resolve(s['total_tokens'],eligible=measurement['graph_eligible'])!=measurement['physical_rows']:
        raise ValueError('Prediction rows do not match the calibrated padding policy')
    kind=phase(s);model=artifact['models'].get(kind)
    if model is None:
        return positive(predicted_ms)
    if not allow_extrapolation and not artifact['coverage'][kind][0]<=s['total_tokens']<=artifact['coverage'][kind][1]:
        return positive(predicted_ms)
    x=features(measurement,predicted_ms)
    bounds=artifact['feature_bounds'][kind]
    if not allow_extrapolation and any(v<lo-1e-12 or v>hi+1e-12 for v,lo,hi in zip(x,bounds['low'],bounds['high'])):
        return positive(predicted_ms)
    value=float(model.predict([x])[0])
    policy=artifact.get('correction_policy',{}).get(kind,dict(alpha=1.,deadband=0.))
    return positive(predicted_ms)*math.exp(shrink_log_ratio(value,policy))


class FullModelResidualPredictor:
    """Opt-in facade: correct totals while retaining PaddingAwarePredictor's row policy."""
    def __init__(self, padded_predictor, artifact, baseline_id, *, allow_extrapolation=False):
        if artifact['baseline_id'] != baseline_id:
            raise ValueError('Residual RF does not match the current padded baseline')
        policy=padded_predictor.policy; expected=artifact['padding_policy']
        if not policy.enabled or list(policy.capture_sizes)!=expected['capture_sizes'] or list(policy.operation_keys)!=expected['operation_keys']:
            raise ValueError('Residual RF padding policy changed')
        if type(allow_extrapolation) is not bool:raise ValueError('allow_extrapolation must be an explicit boolean')
        self.padded_predictor=padded_predictor;self.artifact=artifact;self.baseline_id=baseline_id
        self.allow_extrapolation=allow_extrapolation
        from threading import RLock
        self._prediction_lock=RLock()

    def estimate_step_latency(self, sched_output, step_id=-1, *, eligible):
        from doolyprof.calibration.records import scheduler_state
        if not sched_output.total_num_scheduled_tokens:
            return self.padded_predictor.estimate_step_latency(sched_output,step_id,eligible=eligible)
        row=dict(scheduler=scheduler_state(sched_output),graph_eligible=eligible,
                 physical_rows=self.padded_predictor.policy.resolve(int(sched_output.total_num_scheduled_tokens),eligible=eligible))
        from doolyprof.calibration.baseline import predict_strict, IncompletePrediction
        try:
            with self._prediction_lock:
                base=predict_strict(self.padded_predictor.predictor,self.padded_predictor,row,
                                    require_evidence=False,step_id=step_id)
        except IncompletePrediction as error:
            raise ValueError('Incomplete padded baseline: '+str(error)) from error
        return correct(self.artifact,self.baseline_id,row,base,allow_extrapolation=self.allow_extrapolation)
