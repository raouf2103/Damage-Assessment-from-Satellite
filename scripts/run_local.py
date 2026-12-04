"""Exécute les cellules de code d'un notebook (sans Jupyter) pour tester hors Kaggle. Usage : python scripts/run_local.py notebooks/01_...ipynb"""
import json, os, sys, traceback
import matplotlib
matplotlib.use("Agg")
import builtins
builtins.display = lambda x: print(x if not hasattr(x, "to_string") else x.to_string()[:3000])
nb = json.load(open(sys.argv[1]))
g = {"__name__": "__main__"}
os.chdir(os.path.dirname(os.path.abspath(sys.argv[1])))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    print(f"\n----- cellule {i} -----", flush=True)
    try:
        exec(compile(src, f"cell{i}", "exec"), g)
    except Exception:
        traceback.print_exc(); sys.exit(1)
print("\nNOTEBOOK OK")
