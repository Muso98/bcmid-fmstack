import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
exec(open(SRC("analysis/bcmid_final_stats.py")).read().split("rows = []")[0])
meta = pd.read_csv(_os.path.join(ROOT, "splits", "case_meta.csv"), dtype={"case_id": str}).set_index("case_id").loc[cid]
h = (meta.scB.values == 0) & (meta.year.values <= 2020); hi_ = np.where(h)[0]
gh = groups[h]; ugh = np.unique(gh); r = np.random.default_rng(1)
BH = [np.concatenate([hi_[gh == g] for g in r.choice(ugh, len(ugh))]) for _ in range(2000)]
def test(a, b, fn, BS):
    d = []
    for ix in BS:
        try: d.append(fn(y[ix], P[a][ix]) - fn(y[ix], P[b][ix]))
        except ValueError: pass
    d = np.array(d); return round(fn(y[BS[0][:0]] if False else y[np.unique(np.concatenate(BS[:1]))], P[a][np.unique(np.concatenate(BS[:1]))]) if False else 0, 3), np.percentile(d, [2.5, 97.5]).round(3), round(max(2*min((d<=0).mean(), (d>=0).mean()), 1/len(d)), 4)
bal = lambda y, P: balanced_accuracy_score(y, P.argmax(1))
for a, b in [("stack2", "lr_concat"), ("stack2", "mlp_concat"), ("stack3", "lr_concat"), ("stack3", "mlp_concat")]:
    print(a, "vs", b, "| all: bal_acc Δ", round(bal(y, P[a]) - bal(y, P[b]), 3), test(a, b, bal, BOOT)[1:],
          "| homogeneous subset macro Δ", round(macro(y[h], P[a][h]) - macro(y[h], P[b][h]), 3), test(a, b, macro, BH)[1:])
