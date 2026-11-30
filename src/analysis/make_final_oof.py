import os as _os; ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))); SRC = lambda p: _os.path.join(ROOT, "src", p); WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))  # paths
import warnings; warnings.filterwarnings("ignore")
import sys, pickle, numpy as np, pandas as pd
exec(open(SRC("models/stack_combo.py")).read().split("combos = {")[0])
sys.argv = ["x", "--stage", "fuse", "--work", WORK + "/tok", "--data_root", "/tmp"]
import importlib.util
spec = importlib.util.spec_from_file_location("bb", SRC("models/bcmid_baseline.py")); bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
cid = bb.load_cases().case_id.tolist()
def save(name, P): pd.DataFrame(dict(case_id=cid, y=y, p0=P[:, 0], p1=P[:, 1], p2=P[:, 2])).to_csv(f"{WORK}/final/{name}.csv", index=False)
save("stack2", stack(["mc", "sig"])); save("stack3", stack(["mc", "dino_mg", "sig"]))
save("stack3_mgonly", stack(["mc", "dino_mg"]))
for n in ("mc", "sig", "dino_mg"): save("lr_" + n, B[n]["P"])
def std(f, name):
    d = pd.read_csv(f, dtype={"case_id": str}).groupby("case_id")[["p0", "p1", "p2", "y"]].mean().reindex(cid)
    d.index.name = "case_id"; d = d.reset_index(); d["y"] = d.y.astype(int); d[["case_id", "y", "p0", "p1", "p2"]].to_csv(f"{WORK}/final/{name}.csv", index=False)
for f, n in [(WORK + "/res4/cnn/oof_mg_mean_nouman.csv", "cnn_mg"), (WORK + "/res4/cnn/oof_us_mean_nouman.csv", "cnn_us"),
             (WORK + "/res4/cnn/oof_late_mg+us_mean_nouman.csv", "cnn_mean"), (WORK + "/res4/cnn/oof_late_mg+us_concat_nouman.csv", "cnn_concat"),
             (WORK + "/res4/fm/oof_late_fm_mg_mean_nouman.csv", "mlp_mg"), (WORK + "/res4/fm/oof_late_fm_us_mean_nouman.csv", "mlp_us"),
             (WORK + "/res4/fm/oof_late_fm_mg+us_mean_nouman.csv", "mlp_mean"), (WORK + "/res4/fm/oof_late_fm_mg+us_concat_nouman.csv", "mlp_concat"),
             (WORK + "/res4/fm/oof_late_fm_mg+us_concat_nouman_md0.2_dropus.csv", "mlp_concat_noUS"), (WORK + "/res4/fm/oof_late_fm_mg+us_concat_nouman_md0.2_dropmg.csv", "mlp_concat_noMG"),
             (WORK + "/res3/oof_lr_emb_MG+US.csv", "lr_concat"), (WORK + "/res3/oof_lr_concept_MG+US.csv", "concept")]:
    std(f, n)
import glob; print(sorted(glob.glob(WORK + "/final/*.csv")))
for f in sorted(glob.glob(WORK + "/final/*.csv")):
    d = pd.read_csv(f); assert d.isna().sum().sum() == 0, f; assert (d.y.values == y).all(), f
print("ok")
