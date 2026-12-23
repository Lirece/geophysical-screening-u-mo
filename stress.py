from models import *
from ordering import ranking, budget_count
save = write
from scipy.stats import rankdata

def run(s):
    source = s[(s.task=="Mo") & (s.model=="Ridge") & (s["mode"]=="A")]
    rows = []
    for k,(scheme,held,tr,te) in enumerate(FOLDS):
        if k not in set(source.fold): continue
        frame = D.iloc[te]
        n = len(te)
        logres = np.log10(frame.RES.to_numpy()+.001)
        noise = np.random.default_rng([42,k]).uniform(-1,1,(32,n))
        truth = B["Mo"][te]
        for f in [f"F0{i}" for i in range(4,10)]:
            stored = source[(source.fold==k) & (source.feature==f)].set_index("i").loc[te]
            pre = Transform(tr,f,"absolute")
            est = fit("Ridge",pre.a,tr,"Mo")
            original = stored["rank"].to_numpy()
            np.testing.assert_allclose(est(pre.apply(frame,"A")),stored.rank_score,rtol=1e-11,atol=1e-12)
            np.testing.assert_array_equal(ranking(stored.rank_score.to_numpy(),TIE[te]),original)
            for amp in [.1,.3,.5,1.]:
                if f=="F04":
                    ranks=np.tile(original,(32,1))
                else:
                    lr=np.maximum(-3,logres[None,:]+amp*noise)
                    changed=frame.iloc[np.tile(np.arange(n),32)].copy()
                    v=lr.ravel()
                    changed["RES"]=np.maximum(0,np.power(10.,v)-.001)
                    changed["RES log"]=v
                    changed["RES log*Vp"]=v*changed.Vp
                    p=est(pre.apply(changed,"A")).reshape(32,n)
                    ranks=np.stack([ranking(row,TIE[te]) for row in p])
                assert np.all(np.sort(ranks,axis=1)==np.arange(1,n+1))
                rho=1-6*np.square(ranks-original).sum(axis=1)/(n*(n*n-1)) if n>1 else np.full(32,np.nan)
                for pct in [20,30]:
                    cut=budget_count(n, pct)
                    old=original<=cut
                    new=ranks<=cut
                    inter=(new & old).sum(axis=1)
                    hits=(new @ truth).astype(int)
                    h0=int(old @ truth)
                    for dr in range(32):
                        rows.append((scheme,held,k,f,amp,pct,dr,n,cut,h0,hits[dr],hits[dr]-h0,rho[dr],inter[dr]/(2*cut-inter[dr])))
    raw=pd.DataFrame(rows,columns="scheme held fold feature amplitude budget draw n sent original_hits hits delta_hits rho Jaccard".split())
    save(raw,"ridge_perturb_fold_draw.csv.gz")
    key=["scheme","feature","amplitude","budget"]
    draws=raw.groupby(key+["draw"]).agg(original_hits=("original_hits","sum"),hits=("hits","sum"),rho=("rho","mean"),Jaccard=("Jaccard","mean")).reset_index()
    summary=draws.groupby(key).agg(original_hits=("original_hits","first"),hits_mean=("hits","mean"),hits_min=("hits","min"),hits_max=("hits","max"),
                                mean_rank_rho=("rho","mean"),mean_Jaccard=("Jaccard","mean"),draws=("draw","size")).reset_index()
    summary["delta_mean"]=summary.hits_mean-summary.original_hits
    summary["delta_min"]=summary.hits_min-summary.original_hits
    summary["delta_max"]=summary.hits_max-summary.original_hits
    assert (raw.loc[raw.feature=="F04","delta_hits"]==0).all() and (raw.loc[raw.feature=="F04","Jaccard"]==1).all()
    save(summary,"ridge_perturbation.csv")
    return summary
