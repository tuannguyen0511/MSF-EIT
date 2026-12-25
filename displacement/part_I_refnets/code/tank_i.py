"""Networks of part I on the measured tank frames. Reads parts B and F, writes tank_results/."""
import sys, json; from pathlib import Path
I = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(I.parent / "part_H_checks/code"), str(I.parent / "part_E_selfcal/code")]
import base, ops; ops.URL = (I.parents[1] / "ref/j2c2_info.mat").as_uri()
P = I.parent / "part_F_tankshift/code/analyse_f.py"; src = P.read_text(encoding="utf8"); __file__ = str(P); exec(compile(src[:src.index("rng = np.random.default_rng(20261224)")], "analyse_f", "exec"))
from train_i import build, ZFref, feat
O = I / "tank_results"; SD_ = (42, 43, 44); N = nets(F, ("B2-geo", "B2-nom", "MSF-nom"), SD_)
for s in SD_:
    q = torch.load(I.parent / f"part_H_checks/checkpoints/ZF-ref_s{s}/selected.pt", map_location="cpu", weights_only=False); n = ZFref(); n.load_state_dict(q["model"]); N["ZF-ref", s] = n.cuda().eval(); m_, s_ = q["m"].cuda(), q["sd"].cuda()
    for a in ("B2-nom-ref", "B2-geo-ref"): q = torch.load(I / f"checkpoints/{a}_s{s}/selected.pt", map_location="cpu", weights_only=False); n = build(o, s); n.load_state_dict(q["model"]); N[a, s] = n.cuda().eval()
xy = (np.arange(64) + .5) / 32 - 1; X, Y = np.meshgrid(xy, xy[::-1]); dice = lambda a, b: 2 * np.count_nonzero(a & b) / max(a.sum() + b.sum(), 1)
def met(im, lg, p):
    g = DISK & ((X - p / 80)**2 + Y**2 <= (1 / 8)**2); a = np.abs(im) * DISK; h = a >= .5 * a.max(); w = a * h; c = np.array([(w * X).sum(), (w * Y).sum()]) / w.sum(); su = (lg > 0) & DISK if lg is not None else a > .05
    return dict(D_mask=dice(su, g), D_half=dice(h & DISK, g), pe_mm=80 * float(np.hypot(c[0] - p / 80, c[1])), area=float(su.sum() / g.sum()))
def recon(v, ref, k, ang):
    """{(method, angles, seed or 'mean'): (image, logit)}; ang: name -> 16 angles in degrees"""
    ca, bd = o.cal(T(v - ref), T(ref), torch.tensor([k], device="cuda")); z, r = o.z(ca, bd), feat(T(ref), bd, m_, s_); G = {n: F.gn(ca, bd, F.th0[None] + torch.deg2rad(torch.tensor(np.asarray(a), device="cuda", dtype=F64))[None]) for n, a in ang.items()}; R = {("GN", n, "mean"): (g[0].cpu().numpy(), None) for n, g in G.items()}; f = lambda x: tuple(q.reshape(64, 64).float().cpu().numpy() * DISK for q in x[:2])
    with torch.inference_mode():
        for s in SD_:
            R["B2-nom", "nominal", s] = f(N["B2-nom", s](G["nominal"])); R["MSF-nom", "nominal", s] = f(o.forward("MSF-nom", N["MSF-nom", s], ca, bd)); R["ZF-ref", "none", s] = f(N["ZF-ref", s](z, bd, r)); R["B2-nom-ref", "nominal", s] = f(N["B2-nom-ref", s](G["nominal"], z, bd, r))
            for n, g in G.items(): R["B2-geo", n, s] = f(N["B2-geo", s](g)); R["B2-geo-ref", n, s] = f(N["B2-geo-ref", s](g, z, bd, r))
    for m, n in {q[:2] for q in R if q[0] != "GN"}: R[m, n, "mean"] = tuple(np.mean([R[m, n, s][j] for s in SD_], 0) for j in (0, 1))
    return R, r
rows, IM, FT = [], {}, []; cc = lambda x, y: float(np.corrcoef(x[DISK], y[DISK])[0, 1]); rc = lambda x, y: float(np.linalg.norm((x - y)[DISK]) / np.linalg.norm(y[DISK]))
old = np.load(F_ / "results/images.npz"); G1 = []
for b in "AB":
    for r in ("r1", "r2"):
        for k in range(17):
            bs = None
            for c in ("N", "E7", "E2_E11", "all4"):
                ref = st[f"{b}_bg_{c}_{r}"]; an = dict(nominal=np.zeros(16), ridge=E("ridge", f"{b}_bg_{c}_{r}", k), stated=truth(b, c)); R, ft = recon(st[f"{b}_P3_{c}"], ref, k, an)
                if c == "N": bs = {(m, s): R[m, n, s][0] for m, n, s in R if n in ("nominal", "none")}
                if k == 0: FT.append(dict(exp="F", state=f"{b}_{c}_{r}", rms=float(ft.square().mean().sqrt()), max=float(ft.abs().max()))); IM.update({f"F|{b}|{c}|{r}|{m}|{n}": x[0] for (m, n, s), x in R.items() if s == "mean"}); IM.update({f"Fsup|{b}|{c}|{r}|{m}|{n}": x[1] for (m, n, s), x in R.items() if s == "mean" and x[1] is not None})
                if k == 0 and r == "r2":
                    for m, q in (("GN", "GN"), ("B2-geo", "B2")): G1 += [np.abs(R[m, n, "mean"][0] - old[f"{b}_N_{q}" if c == "N" else f"{b}_{c}_{n}_{q}"])[DISK].max() / np.abs(old[f"{b}_N_{q}"]).max() for n in (("nominal",) if c == "N" else ("nominal", "ridge", "stated"))]
                rows += [dict(exp="F", batch=b, state=c, ref=r, k=k, method=m, angles=n, seed=s, **met(*x, 45.), rel=rc(x[0], bs[m, s]), corr=cc(x[0], bs[m, s])) for (m, n, s), x in R.items()]
print("GATE_T1 part F images, max difference relative to maximum: %.1e" % max(G1)); B = I.parent / "part_B_tank"; s1 = {}; ob = np.load(B / "out/tank_images.npz"); G2 = []
for js in sorted((B / "data/MSF_thucnghiem_bosung").glob("*.json")): q = pd.read_csv(js.with_name("_".join(js.stem.split("_")[:3]) + ".csv")); s1[js.stem.split("_", 4)[4]] = np.mean([-(g.sort_values("idx")).pipe(lambda g: g.real_ohm[g.touches_drive == 0]).values for _, g in q.groupby("sweep")], 0)
S_ = [tuple(x) for x in SETS]
for p, ref in (("P3", "bg_full"), ("P1", "bg_full_end")):
    for d, S in (("full_a", ()), ("full_b", ()), ("full_c", ()), ("det5", (4,)), ("det13", (12,)), ("det5_13", (4, 12))):
        k = S_.index(S); R, ft = recon(s1[f"{p}_{d}"], s1[ref], k, dict(nominal=np.zeros(16), ridge=est.ridge(k, T(s1["bg_full"])).cpu().numpy()[0])); g0 = ob[f"{p}__{d}{'_physical' if S else ''}__GN__None"]; G2.append(np.abs(np.nan_to_num(R["GN", "nominal", "mean"][0]) - np.nan_to_num(g0))[DISK].max() / np.nanmax(np.abs(g0[DISK])))
        rows += [dict(exp="B", batch=p, state=d, ref=ref, k=k, method=m, angles=n, seed=s, **met(*x, dict(P3=45., P1=65.)[p])) for (m, n, s), x in R.items()]; IM.update({f"B|{p}|{d}|{m}|{n}": x[0] for (m, n, s), x in R.items() if s == "mean"}); FT.append(dict(exp="B", state=f"{p}_{d}", rms=float(ft.square().mean().sqrt()), max=float(ft.abs().max())))
print("GATE_T2 part B GN images: %.1e" % max(G2)); D = pd.DataFrame(rows); D.to_csv(O / "tank_images.csv", index=False); np.savez_compressed(O / "tank_images.npz", **IM); FT = pd.DataFrame(FT); FT.to_csv(O / "features.csv", index=False); print(FT.groupby("exp")[["rms", "max"]].agg(["min", "max"]).round(2).to_string()); print("TANK_I=DONE")
