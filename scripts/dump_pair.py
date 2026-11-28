"""Dump per-subject S3p/S4 accuracy for a DE/cov pair, as JSON on stdout."""
import json, os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
from read_arm import load, pick_method, modal_seeds
out = {}
for rep, d in (("de", sys.argv[1]), ("cov", sys.argv[2])):
    for cell in ("S3p", "S4"):
        by, sds = load(d, cell, "accuracy", with_seeds=True)
        name, vals = pick_method(by, None)
        out[f"{rep}_{cell}"] = {str(k): float(v) for k, v in vals.items()}
        out[f"{rep}_{cell}_seeds"] = sorted(str(x) for x in modal_seeds(sds[name]))
print(json.dumps(out))
