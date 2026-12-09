import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import ROOT, WORK, KAGGLE, OUT
import pickle, json
R = pickle.load(open(WORK + '/rev_lora_c.pkl', 'rb'))['R']
C = json.load(open(OUT + '/claims_c.json'))
f3 = lambda x: f"{x:.3f}"; num = lambda x: f"{x:.3f}".replace("-", "−")
def pv(p): return "p < 0.001" if p < 0.001 else (f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}")
def d(k): r = R[k]; return f"{'+' if r['delta'] >= 0 else '−'}{abs(r['delta']):.3f}, 95% CI {num(r['lo'])} to {num(r['hi'])}, {pv(r['p'])}"
tm, tu, ts = R["tuned_mg"], R["tuned_us"], R["tuned_lorastack"]
C["lora_grid_method_note"] = ("The original setting (rank 8, learning rate 10⁻⁴) was part of this grid, so each outer fold chose among five configurations, "
                              "and the selected configuration differed between folds.")
C["lora_grid_result"] = (f"Selecting the rank and learning rate on the inner validation split did not change this. Tuned LoRA reached {f3(tu['macro'])} "
    f"({tu['lo']:.3f}–{tu['hi']:.3f}) for US and {f3(tm['macro'])} ({tm['lo']:.3f}–{tm['hi']:.3f}) for MG. The differences to the frozen models were {d('tuned_us_minus_frozen').replace(', 95% CI', ' (95% CI')}) and "
    f"{d('tuned_mg_minus_frozen').replace(', 95% CI', ' (95% CI')}), and the five configurations ranged from {f3(min(R[k] for k in R if k.endswith('_us') and k.startswith('r')))} to "
    f"{f3(max(R[k] for k in R if k.endswith('_us') and k.startswith('r')))} for US and {f3(min(R[k] for k in R if k.endswith('_mg') and k.startswith('r')))} to "
    f"{f3(max(R[k] for k in R if k.endswith('_mg') and k.startswith('r')))} for MG.")
C["lora_discussion"] = (f"Tuning the adapter rank and learning rate on the inner validation split did not help, and tuned LoRA-Stack ({f3(ts['macro'])}) remained "
                        f"close to FM-Stack built the same way ({d('fs_iv_minus_tuned_ls')}).")
C["lora_runtime"] = "7.5 min per single-modality training (about 7.5 h for each grid of 60 trainings)"
C["lora_tuned_rows"] = [["LoRA-Stack, tuned^d^", f"{f3(ts['macro'])} ({ts['lo']:.3f}–{ts['hi']:.3f})", f3(ts['routine']), f3(ts['indet']), f3(ts['pos']), "—", "—"]]
C["lora_tuned_foot"] = ("^d^ Rank (4, 8, 16) and adapter learning rate (10⁻⁴, 3 × 10⁻⁴) of each single-modality LoRA model selected per outer fold on the inner "
                        f"validation split. Tuned single-modality LoRA reached {f3(tu['macro'])} (US) and {f3(tm['macro'])} (MG).")
C["lora_tuned_ls_vs_fs"] = d("fs_iv_minus_tuned_ls")
json.dump(C, open(OUT + '/claims_c.json', 'w'), indent=1, ensure_ascii=False)
print(C["lora_grid_result"]); print(C["lora_discussion"])
