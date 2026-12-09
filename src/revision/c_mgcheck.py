import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import ROOT, WORK, KAGGLE, OUT
import zipfile, io, glob, pandas as pd
z = sorted(glob.glob(KAGGLE + '/*results_reports*.zip'))[-1]; Z = zipfile.ZipFile(z)
D = pd.read_csv(io.BytesIO(Z.read('mg_preproc_check.csv')))
print(len(D), "images; inverted", int(D.inverted.sum()), "; per H x W:", D.groupby(['H', 'W']).inverted.agg(['size', 'sum']).to_dict())
print(D.crop_frac.describe()); print(D.sort_values('crop_frac').head(10)[['file', 'crop_frac', 'inverted']])
for n in Z.namelist():
    if n.startswith('mg_crops'): open(OUT + '/' + n, 'wb').write(Z.read(n))
