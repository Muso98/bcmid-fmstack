"""Every number quoted in the revised manuscript, computed from the stored result files (claims ledger)."""
import sys, pickle, json, os; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"
def ci3(lo, hi): return f"{lo:.3f}–{hi:.3f}"
def sgn(x): return f"+{x:.3f}" if x >= 0 else f"−{abs(x):.3f}"
def num(x): return f"{x:.3f}".replace("-", "−")
def pv(p):
    if p < 0.001: return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"
N = {}
ST = pickle.load(open(WORK + '/rev_stats.pkl', 'rb')); SS = pickle.load(open(WORK + '/rev_subsets_summary.pkl', 'rb')); EX = pickle.load(open(WORK + '/rev_external.pkl', 'rb'))
PC = ST["perclass"].set_index("model")
for k, key in [("FM-Stack", "stack"), ("Early fusion (LR)", "early"), ("MLP fusion", "mlp"), ("US only", "us"), ("MG only", "mg"), ("FM-Stack+", "stackp"),
               ("CNN fusion", "cnn"), ("MDL-IIA-style", "iia"), ("Concept bottleneck", "concept"), ("LoRA fusion", "lora"), ("LoRA US", "lora_us"), ("LoRA MG", "lora_mg")]:
    r = PC.loc[k]
    N[f"{key}_macro"] = f3(r.macro); N[f"{key}_ci"] = ci3(r.macro_lo, r.macro_hi)
    for c in ["routine", "indet", "pos"]: N[f"{key}_{c}"] = f3(r[c]); N[f"{key}_{c}_ci"] = ci3(r[c + "_lo"], r[c + "_hi"])
    N[f"{key}_balacc"] = f3(r.bal_acc); N[f"{key}_f1"] = f3(r.macro_f1)
pp = ST["perclass_paired"]
def pair(a, b, c): return pp[(pp.a == a) & (pp.b == b) & (pp.cls == c)].iloc[0]
for a, b, key in [("US only", "MG only", "us_mg"), ("FM-Stack", "US only", "stack_us"), ("FM-Stack", "MG only", "stack_mg"), ("FM-Stack", "Early fusion (LR)", "stack_early"), ("FM-Stack", "LoRA fusion", "stack_lora"), ("LoRA US", "LoRA MG", "lorus_lormg")]:
    for c in ["routine", "indet", "pos"]:
        r = pair(a, b, c); N[f"pc_{key}_{c}"] = sgn(r.delta); N[f"pc_{key}_{c}_ci"] = f"{num(r.lo)} to {num(r.hi)}"; N[f"pc_{key}_{c}_p"] = pv(r.p); N[f"pc_{key}_{c}_ph"] = pv(r.p_holm_within_pair)
ss = ST["single_seed"].set_index("model")
for k, key in [("FM-Stack", "stack"), ("US only", "us"), ("MG only", "mg"), ("CNN fusion", "cnn"), ("MDL-IIA-style", "iia"), ("LoRA fusion", "lora")]:
    r = ss.loc[k]; N[f"ss_{key}"] = ", ".join(f3(r[f"seed{i}"]) for i in range(3)); N[f"ss_{key}_mean"] = f3(r.seed_mean); N[f"fold_{key}"] = f"{r.fold_mean:.3f} ± {r.fold_sd:.3f}"
nb = ST["nadeau_bengio"].set_index("comparison")
for b, key in [("US only", "us"), ("MG only", "mg"), ("CNN fusion", "cnn"), ("MDL-IIA-style", "iia"), ("LoRA fusion", "lora")]:
    r = nb.loc[f"FM-Stack vs {b}"]; N[f"nb_{key}"] = f"{sgn(r.delta)} ({num(r.lo)} to {num(r.hi)}, {pv(r.p)})"
mi = ST["meta_inputs"].set_index("inputs"); N["meta_clr"] = f3(mi.loc["clr", "macro"]); N["meta_lo2"] = f3(mi.loc["logodds2", "macro"])
dm = ST["drop_modality"]
for d_ in ["MG", "US"]:
    for c in ["routine", "indet", "pos"]:
        r = dm[(dm.dropped == d_) & (dm.cls == c)].iloc[0]; N[f"drop_{d_}_{c}"] = f"{f3(r.auc_full)} → {f3(r.auc_dropped)}"; N[f"drop_{d_}_{c}_d"] = f"{num(r["drop"])} ({num(r.lo)} to {num(r.hi)}, {pv(r.p)})"
mc = ST["meta_coef"]
for how in ["log", "clr"]:
    for c in ["routine", "indet", "pos"]:
        r = mc[(mc.inputs == how) & (mc.cls == c)].iloc[0]; N[f"coef_{how}_{c}_mg"] = f"{r.mg_own:.2f} ± {r.mg_own_sd:.2f}"; N[f"coef_{how}_{c}_us"] = f"{r.us_own:.2f} ± {r.us_own_sd:.2f}"
cd = ST["C_dist"].set_index("base")
for b in ["MG", "US"]: N[f"C_{b}_lower"] = f"{cd.loc[b, 'at_lower'] * 15:.0f}"; N[f"C_{b}_upper"] = f"{cd.loc[b, 'at_upper'] * 15:.0f}"
cal = ST["calibration"].set_index("model")
for k, key in [("FM-Stack", "stack"), ("Early fusion (LR)", "early"), ("CNN fusion", "cnn"), ("MDL-IIA-style", "iia")]:
    r = cal.loc[k]
    for c in ["ece", "ece_adaptive", "brier", "ece_pc", "ece_pc_adaptive", "brier_pc", "macro_pc", "f1_pc", "balacc_pc"]: N[f"cal_{key}_{c}"] = f3(r[c])
N["conf_pc"] = ST["confusion_pc"]; N["conf_argmax"] = ST["confusion_argmax"]
d = ST["dca_pc_train"]
for t in [0.1, 0.2, 0.3, 0.5]: N[f"dca_{int(t * 100)}"] = f3(d[t]["model"]); N[f"dca_all_{int(t * 100)}"] = num(d[t]["treat_all"])
N["prev_pos"] = f"{ST['prevalence_pos']:.3f}"
uf = ST["us_frames_by_class"]
for c in ["routine", "indet", "pos"]: N[f"usf_{c}"] = f"{uf.loc[c, 'mean']:.1f}"; N[f"usf_{c}_med"] = f"{uf.loc[c, '50%']:.0f}"
stt = ST["strata"]
for s in stt.stratum.unique():
    for m in stt.model.unique():
        r = stt[(stt.stratum == s) & (stt.model == m)].iloc[0]; N[f"str_{s}_{m}"] = f"{f3(r.macro)} ({ci3(r.lo, r.hi)})"; N[f"str_{s}_n"] = f"{r.n}"
md = ST["mdd"].set_index("comparison"); N["mdd_early"] = f3(md.loc["FM-Stack vs Early fusion (LR)", "mdd80"]); N["mdd_us"] = f3(md.loc["FM-Stack vs US only", "mdd80"])
ls = ST["lora_stack"].set_index("model")
for k, key in [("LoRA-Stack (meta on inner validation)", "ls_iv"), ("LoRA-Stack (cross-fitted meta)", "ls_cf"), ("FM-Stack (meta on inner validation)", "fs_iv"), ("FM-Stack (cross-fitted meta)", "fs_cf")]:
    r = ls.loc[k]; N[f"{key}"] = f3(r.macro); N[f"{key}_ci"] = ci3(r.lo, r.hi); N[f"{key}_indet"] = f3(r.indet); N[f"{key}_pos"] = f3(r.pos); N[f"{key}_routine"] = f3(r.routine)
lp = ST["lora_stack_pairs"].set_index("comparison")
for k, key in [("FM-Stack (meta on inner validation) vs matching LoRA-Stack", "d_iv"), ("FM-Stack (cross-fitted meta) vs matching LoRA-Stack", "d_cf"), ("LoRA-Stack (inner val) vs LoRA fusion", "d_lsiv_lora"), ("LoRA-Stack (cross-fit) vs LoRA fusion", "d_lscf_lora")]:
    r = lp.loc[k]; N[key] = f"{sgn(r.delta)} ({num(r.lo)} to {num(r.hi)}, {pv(r.p)})"
A = SS["table"]; Bp = SS["pairs"]
for s in A.set.unique():
    for m in ["stack", "early", "us", "mg"]:
        r = A[(A.set == s) & (A.model == m)].iloc[0]
        N[f"sub_{s}_{m}"] = f3(r.macro); N[f"sub_{s}_{m}_ci"] = ci3(r.lo, r.hi)
        for c in ["routine", "indet", "pos"]: N[f"sub_{s}_{m}_{c}"] = f3(r[c])
        if r.get("reevaluated", np.nan) == r.get("reevaluated", np.nan): N[f"sub_{s}_{m}_re"] = f3(r.reevaluated)
    N[f"sub_{s}_n"] = str(A[A.set == s].n.values[0]); N[f"sub_{s}_counts"] = A[A.set == s].counts.values[0]
    for _, r in Bp[Bp.set == s].iterrows():
        key = {"stack vs us": "su", "stack vs mg": "sm", "stack vs early": "se", "US vs MG, indet class": "umi", "US vs MG, pos class": "ump"}[r.comparison]
        N[f"sub_{s}_{key}"] = f"{sgn(r.delta)} ({num(r.lo)} to {num(r.hi)}, {pv(r.p)}{', Holm ' + pv(r.p_holm) if r.p_holm == r.p_holm else ''})"
        N[f"sub_{s}_{key}_d"] = sgn(r.delta)
E_ = EX["external"]
def ex(ds, st): return E_[(E_.dataset == ds) & (E_.setting == st)].iloc[0]
for st_, key in [("no alignment", "na"), ("whole-set alignment", "wa")]:
    r = ex("KAU-BCMD (MG) CI", st_); N[f"kau_{key}"] = f"{f3(r.macro)} ({ci3(r.lo, r.hi)})"
for st_, key in [("random batch of 20 (class-agnostic)", "b20"), ("random batch of 50 (class-agnostic)", "b50"), ("batch of 50, routine only", "rout"), ("batch of 50, 1:1:1", "bal"), ("batch of 50, positive-enriched 1:1:2", "posen")]:
    r = ex("KAU-BCMD (MG)", st_); N[f"kau_{key}"] = f"{f3(r.macro)} ({ci3(r.lo, r.hi)})"
    r = ex("BUS-BRA (US)", st_); N[f"bus_{key}"] = f"{f3(r.macro)} ({ci3(r.lo, r.hi)})"
N["bus_na"] = f3(ex("BUS-BRA (US)", "no alignment").macro); N["bus_wa"] = f3(ex("BUS-BRA (US)", "whole-set alignment").macro)
N["bus_mal_na"] = f3(ex("BUS-BRA (US)", "malignancy (pathology), no alignment").macro); N["bus_mal_wa"] = f3(ex("BUS-BRA (US)", "malignancy (pathology), whole-set alignment").macro)
N["kau_counts"] = EX["kau_counts"]; N["bus_counts"] = EX["bus_counts"]
# per-category accuracy of FM-Stack at argmax and prior-corrected
OOF = ROOT + "/results/oof"
Ps = pd.read_csv(f"{OOF}/stack2.csv", dtype={"case_id": str}).set_index("case_id").loc[CID][["p0", "p1", "p2"]].values
acc = {}
for b in range(7):
    m = BIRADS == b; acc[b] = (int(m.sum()), float((Ps[m].argmax(1) == Y[m]).mean()))
N["acc_by_birads"] = ", ".join(f"{acc[b][1]:.2f} for BI-RADS {b} (n = {acc[b][0]})" for b in range(7))
N["birads_counts"] = {b: int((BIRADS == b).sum()) for b in range(7)}
json.dump({k: (v if isinstance(v, (str, int, float)) else str(v)) for k, v in N.items()}, open(OUT + '/numbers.json', 'w'), indent=0, ensure_ascii=False)
print(len(N)); print(N["acc_by_birads"]); print(N["sub_deconf_su"], N["d_iv"], N["drop_US_indet_d"])
