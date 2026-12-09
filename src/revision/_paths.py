"""Paths used by the revision scripts. Override with BCMID_WORK and BCMID_KAGGLE."""
import os as _os
ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
WORK = _os.environ.get("BCMID_WORK", _os.path.join(ROOT, "work"))      # tok/, cache5/, ext/ (see README)
KAGGLE = _os.environ.get("BCMID_KAGGLE", _os.path.join(ROOT, "kaggle_outputs"))  # Kaggle result zips
OUT = _os.path.join(ROOT, "results", "revision")
