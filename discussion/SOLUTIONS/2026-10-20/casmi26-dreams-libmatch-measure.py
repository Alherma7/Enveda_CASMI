# CASMI26 D1 (pre-registered, DENEY_KAYDI.md section 6): does a DreaMS library-match gate rescue engine-1 misses?
# Queries: ahmedberatozer/casmi26-sim1x-oof (sim1x np + nplib, OOF engine-1 top-50). Library: every train.parquet spectrum
# embedded with hengck23's DreaMS embedding model (enveda-180 from hengck23/hengck23-dreams-enveda-casmi26, the rest from
# ahmedberatozer/casmi26-dreams-library-embeddings). Hidden per regime: c1 = the structure's spectra in the query library,
# c2/c3 = all spectra of the structure. Threshold picked on sid-hash half A, reported on half B; test weights c1 .28 / c2 .20 / c3 .52.
import glob, os, time, hashlib
import numpy as np, pandas as pd, torch

T0 = time.time()


def find(name):
    return sorted(glob.glob(f'/kaggle/input/**/{name}', recursive=True), key=len)[0]


dev = 'cuda'
N = 2539608
SHARE = {'c1': 0.28, 'c2': 0.20, 'c3': 0.52}

# ---- library embeddings by train row (L2-normalised float16 on the GPU)
R = torch.empty((N, 1024), dtype=torch.float16, device=dev)
filled = torch.zeros(N, dtype=torch.bool, device=dev)


def put(E, I):
    for s in range(0, len(I), 200_000):
        x = torch.from_numpy(np.asarray(E[s:s + 200_000], np.float32)).to(dev)
        ii = torch.from_numpy(np.asarray(I[s:s + 200_000], np.int64)).to(dev)
        R[ii] = torch.nn.functional.normalize(x, dim=1).half()
        filled[ii] = True


put(np.load(find('Enveda180_DreaMS_embeddings.npy'), mmap_mode='r'),
    pd.read_parquet(find('Enveda180_DreaMS_index.parquet'), columns=['train_idx']).train_idx.values)
put(np.load(find('dreams_rest_emb.npy'), mmap_mode='r'), np.load(find('dreams_rest_idx.npy')))
print('library rows filled', int(filled.sum()), 'of', N, f'{time.time()-T0:.0f}s', flush=True)
assert int(filled.sum()) == N

sm = pd.read_parquet(find('spec_meta.parquet'), columns=['sid', 'lib'])
lib_sid = sm.sid.values.astype(np.int64)
lib_lib = sm.lib.values.astype(np.int64)
st = pd.read_parquet(find('train_structs.parquet'), columns=['sid', 'key']).sort_values('sid')
skey = st.key.values.astype(str)
Q = pd.read_parquet(find('sim1x_oof_np_nplib.parquet'))
print('queries', len(Q), Q.groupby(['fold', 'regime']).size().to_dict(), flush=True)

# ---- top-K library neighbours of every query spectrum
K = 2000
qrows = np.unique(np.concatenate(Q.qidx.values)).astype(np.int64)
nb_idx = np.empty((len(qrows), K), np.int64)
nb_val = np.empty((len(qrows), K), np.float32)
qt = torch.from_numpy(qrows).to(dev)
for s in range(0, len(qrows), 1024):
    qv = R[qt[s:s + 1024]]
    best_v = torch.full((len(qv), K), -2.0, device=dev)
    best_i = torch.full((len(qv), K), -1, dtype=torch.long, device=dev)
    for c in range(0, N, 400_000):
        sim = (qv @ R[c:c + 400_000].T).float()
        v, i = torch.topk(sim, min(K, sim.shape[1]), dim=1)
        v = torch.cat([best_v, v], 1)
        i = torch.cat([best_i, i + c], 1)
        best_v, o = torch.topk(v, K, dim=1)
        best_i = torch.gather(i, 1, o)
    nb_idx[s:s + len(qv)] = best_i.cpu().numpy()
    nb_val[s:s + len(qv)] = best_v.cpu().numpy()
print('kNN done', len(qrows), 'query spectra', f'{time.time()-T0:.0f}s', flush=True)
pos = {int(r): k for k, r in enumerate(qrows)}

# ---- per query: best library structure after hiding the regime's spectra
out = []
for r in Q.itertuples(index=False):
    ks = [pos[int(x)] for x in r.qidx]
    ii = nb_idx[ks].ravel()
    vv = nb_val[ks].ravel()
    hid = (lib_sid[ii] == r.sid)
    if r.regime == 'c1':
        hid &= (lib_lib[ii] == r.qlib)
    ii, vv = ii[~hid], vv[~hid]
    sids = lib_sid[ii]
    o = np.argsort(-vv, kind='stable')
    sids, vv = sids[o], vv[o]
    _, first = np.unique(sids, return_index=True)
    first = np.sort(first)
    top = [(int(sids[j]), float(vv[j])) for j in first[:3]]
    s1, c1v = top[0] if top else (-1, -1.0)
    c2v = top[1][1] if len(top) > 1 else -1.0
    out.append(dict(ug=r.ug, d_sid=s1, d_key=skey[s1] if s1 >= 0 else '', d_cos=c1v, d_margin=c1v - c2v, d_hit=(s1 == r.sid)))
D = Q.merge(pd.DataFrame(out), on='ug')
D['tkey'] = skey[D.sid.values.astype(np.int64)]
D['our_top1'] = D.keys50.map(lambda k: k[0] if len(k) else '')
D['our_hit'] = D.truth_rank == 1
D['half'] = D.sid.map(lambda s: int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 2)
cnt = D.regime.value_counts()
D['w'] = D.regime.map({k: SHARE[k] / (cnt[k] / len(D)) for k in SHARE})
D['rr0'] = np.where((D.truth_rank > 0) & (D.truth_rank <= 25), 1.0 / D.truth_rank.clip(lower=1), 0.0)


def rr_after(r, t, m, p):
    if not (r.d_cos >= t and r.d_margin >= m and r.d_key and r.d_key != r.our_top1):
        return r.rr0
    keys = [k for k in r.keys50 if k != r.d_key]
    keys.insert(p - 1, r.d_key)
    rk = keys.index(r.tkey) + 1 if r.tkey in keys else 0
    return 1.0 / rk if 0 < rk <= 25 else 0.0


print('\nDreaMS top-1 = truth (library structure), by fold x regime:')
print(D.pivot_table(index='fold', columns='regime', values='d_hit', aggfunc='mean').round(3).to_string())
print('\nour OOF top-1 = truth:')
print(D.pivot_table(index='fold', columns='regime', values='our_hit', aggfunc='mean').round(3).to_string())
c1 = D[D.regime == 'c1']
for f in ('np', 'nplib'):
    x = c1[c1.fold == f]
    miss = x[~x.our_hit]
    print(f'\n{f} c1: n {len(x)} | our misses {len(miss)} | DreaMS right on our misses {int(miss.d_hit.sum())} '
          f'| DreaMS wrong where we are right {int((x.our_hit & ~x.d_hit).sum())}')
    for q in (0.5, 0.8, 0.9, 0.95):
        t = float(np.quantile(x.d_cos, q))
        y = x[x.d_cos >= t]
        print(f'   cos >= {t:.3f} (q{q}): n {len(y)} DreaMS precision {y.d_hit.mean():.3f} | ours there {y.our_hit.mean():.3f}')

grid_t = sorted(set(np.round(np.quantile(D.d_cos, np.linspace(0.5, 0.995, 40)), 4)))
grid_m = [0.0, 0.02, 0.05, 0.1]
res = []
for p in (1, 2):
    for t in grid_t:
        for m in grid_m:
            for h in (0, 1):
                x = D[D.half == h]
                d = np.array([rr_after(r, t, m, p) for r in x.itertuples(index=False)]) - x.rr0.values
                w = x.w.values
                isnp = x.fold.values == 'np'
                isc2 = x.regime.values == 'c2'
                fire = (x.d_cos.values >= t) & (x.d_margin.values >= m) & (x.d_key.values != x.our_top1.values)
                res.append(dict(p=p, t=t, m=m, half=h, dmrr=float((d * w).sum() / w.sum()),
                                d_np=float((d[isnp] * w[isnp]).sum() / w[isnp].sum()) if isnp.any() else np.nan,
                                d_c2=float((d[isc2] * w[isc2]).sum() / w.sum()), fire=float((fire * w).sum() / w.sum())))
res = pd.DataFrame(res)
A = res[res.half == 0].sort_values('dmrr', ascending=False)
best = A.iloc[0]
Bm = res[(res.half == 1) & (res.p == best.p) & (res.t == best.t) & (res.m == best.m)].iloc[0]
print('\nbest on A:', best.to_dict())
print('same rule on B:', Bm.to_dict())
gain_wo_c2 = Bm.dmrr - Bm.d_c2
ok = Bm.dmrr >= 0.005 and Bm.d_np > 0 and (-min(Bm.d_c2, 0.0)) <= 0.5 * max(gain_wo_c2, 1e-9)
print('PRE-REGISTERED CRITERIA', 'MET' if ok else 'NOT MET')
print('\ntop 10 rules on A (with B):')
for _, a in A.head(10).iterrows():
    b = res[(res.half == 1) & (res.p == a.p) & (res.t == a.t) & (res.m == a.m)].iloc[0]
    print(f'  p{int(a.p)} t {a.t:.4f} m {a.m:.2f} | A dMRR {a.dmrr:+.4f} fire {a.fire:.3f} | '
          f'B dMRR {b.dmrr:+.4f} np {b.d_np:+.4f} c2 {b.d_c2:+.4f} fire {b.fire:.3f}')
D.drop(columns=['keys50', 'scores50', 'qidx']).to_parquet('d1_queries.parquet', index=False)
res.to_csv('d1_rules.csv', index=False)
print('DONE', f'{time.time()-T0:.0f}s')
