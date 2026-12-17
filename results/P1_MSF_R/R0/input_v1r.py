import numpy as np

def need(ok,msg):
    if not ok: raise RuntimeError(msg)


def ratio(raw,ref):
    raw=np.asarray(raw,np.float64);ref=np.asarray(ref,np.float64)
    need(raw.shape==ref.shape and raw.ndim>=1 and raw.shape[-1]==208,'R_SHAPE')
    need(np.isfinite(raw).all() and np.isfinite(ref).all() and (ref>0).all(),'R_NONFINITE_OR_NONPOSITIVE_REFERENCE')
    r=raw/ref;need(np.isfinite(r).all(),'R_NONFINITE');return r


def noisy_ratio(ref,obj,*,train,seed,epoch,source_tag,p):
    # Exact RNG and arithmetic from frozen sample_noise; expose noisy reference.
    ref=np.asarray(ref,np.float64);obj=np.asarray(obj,np.float64)
    need(ref.shape==obj.shape==(208,),'FRAMES_NOT_208')
    rng=np.random.default_rng(np.random.SeedSequence([int(seed) if train else 0,int(epoch) if train else 0,int(source_tag),int(p)]))
    desired=rng.uniform(40.0,70.0,2) if train else np.array([50.,50.])
    rms=np.array([np.sqrt(np.mean(ref*ref)),np.sqrt(np.mean(obj*obj))]);sd=rms*np.power(10.,-desired/20.)
    noise_ref=rng.normal(0.,sd[0],208);noise_obj=rng.normal(0.,sd[1],208)
    nr=ref+noise_ref;raw=(obj+noise_obj)-nr
    return ratio(raw,nr),raw,nr,desired


def v1r(raw,ref,scaler):
    return np.clip((ratio(raw,ref)-scaler['mean'])/scaler['std'],-8.,8.).astype(np.float32)

