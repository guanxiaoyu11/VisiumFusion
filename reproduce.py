from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
out = root / "build"
out.mkdir(exist_ok=True)
for f in (root / "data").iterdir():
    if f.is_file():
        shutil.copyfile(f, out / f.name)
for script in ["architecture", "regional", "ontology", "supplement"]:
    subprocess.run(
        [sys.executable, str(root / "figures" / (script + ".py"))], cwd=out, check=True
    )
for prefix, count in [("Fig", 5), ("FigS", 14), ("TableS", 12)]:
    ext = ".csv" if prefix.startswith("Table") else ".pdf"
    for i in range(1, count + 1):
        assert (out / (prefix + str(i) + ext)).stat().st_size > 0
print("Generated all 19 figures and 12 supplementary tables in", out)
subprocess.run([sys.executable, str(root / "make_tables.py")], check=True)
