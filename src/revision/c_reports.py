"""Parse BCMID report text: examination type (screening/diagnostic), ACR density, age, BI-RADS per breast, and for BI-RADS 3 cases
which modality the reasons cite. Keyword-based, so counts are approximate and reported as such."""
import sys, re, json, glob, zipfile, io; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from rev_core import *
z = sorted(glob.glob(KAGGLE + '/*results_reports*.zip'))[-1]
Z = zipfile.ZipFile(z); R = pd.read_csv(io.BytesIO(Z.read('bcmid_reports.csv')), dtype={'case_id': str})
R = R[R.text.notna()]; print(len(R), "report files;", R.case_id.nunique(), "cases with a report")
txt = R.groupby('case_id').text.apply(lambda s: "\n".join(s)).to_dict()
out = []
for cid in CID:
    t = txt.get(cid, ""); tl = t.lower()
    screening = bool(re.search(r"screening (study|mammo)", tl)); diagnostic = bool(re.search(r"diagnostic (study|mammo)|follow[- ]?up (study)?|known (malignant|breast cancer)|post[- ]?operative|recurrence|neoadjuvant", tl))
    dens = re.findall(r"acr\s*([abcd])\b", tl)
    age = re.findall(r"(\d{2})\s*(?:years?|yrs?)", tl)
    lr = re.findall(r"(right|left)[^\n]{0,25}?bi-?\s?rads?\s*\(?\s*([0-6])", tl)
    allb = re.findall(r"bi-?\s?rads?\s*\(?\s*([0-6])\s*[abc]?\)?", tl)
    out.append(dict(case_id=cid, has_report=int(bool(t)), y=int(Y[CID.index(cid)]), birads=int(BIRADS[CID.index(cid)]), screening=int(screening), diagnostic=int(diagnostic),
                    density=dens[0].upper() if dens else "", age=int(age[0]) if age else np.nan,
                    per_breast=";".join(f"{a[0][0].upper()}{a[1]}" for a in lr), n_birads_mentions=len(set(allb)),
                    birads_in_report=",".join(sorted(set(allb)))))
D = pd.DataFrame(out); D.to_csv(OUT + '/report_parse.csv', index=False)
res = {}
res['n_with_report'] = int(D.has_report.sum())
res['exam_type_by_class'] = {str(k): v for k, v in pd.crosstab(D.y, [D.screening, D.diagnostic]).to_dict().items()}
res['screening_by_class'] = D[D.has_report == 1].groupby('y').screening.mean().round(3).to_dict()
res['diagnostic_by_class'] = D[D.has_report == 1].groupby('y').diagnostic.mean().round(3).to_dict()
res['density'] = pd.crosstab(D.density, D.y).to_dict()
res['age'] = D.age.describe().round(1).to_dict()
pb = D[D.per_breast != ""]
res['n_per_breast'] = int(len(pb))
def maxb(s): return max(int(x[1]) for x in s.split(";"))
def disagree(s): return len({x[1] for x in s.split(";")}) > 1
res['per_breast_two_categories'] = int(pb.per_breast.map(disagree).sum())
res['case_label_equals_max'] = int((pb.per_breast.map(maxb) == pb.birads).sum())
res['case_label_lower_than_max'] = int((pb.per_breast.map(maxb) > pb.birads).sum())
res['lower_examples'] = pb[pb.per_breast.map(maxb) > pb.birads][['case_id', 'birads', 'per_breast']].head(15).values.tolist()
# BI-RADS 3: which modality the reasons mention in the opinion
b3 = D[D.birads == 3].case_id.tolist(); mod = []
for cid in b3:
    t = txt.get(cid, "").lower(); op = t.split("opinion")[-1] if "opinion" in t else t
    us = bool(re.search(r"sonograph|ultrasound|\bus\b|hypo ?echoic|cyst|fibroadenoma|solid", op)); mg = bool(re.search(r"mammograph|asymmetr|calcif|density|distortion", op))
    mod.append((cid, us, mg))
M_ = pd.DataFrame(mod, columns=['case_id', 'us', 'mg']); res['birads3_n_with_report'] = int(sum(1 for c_ in b3 if txt.get(c_)))
res['birads3_us_only'] = int((M_.us & ~M_.mg).sum()); res['birads3_mg_only'] = int((~M_.us & M_.mg).sum()); res['birads3_both'] = int((M_.us & M_.mg).sum()); res['birads3_none'] = int((~M_.us & ~M_.mg).sum())
json.dump(res, open(OUT + '/reports_summary.json', 'w'), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
