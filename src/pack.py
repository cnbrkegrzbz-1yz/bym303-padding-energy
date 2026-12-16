"""Build the submission ZIP: code, protocol, raw results (including excluded runs), figures and paper.
Left out: .venv, data/ (re-created by prepare_*.py), yedek/ (backups), report/kaynaklar (third-party PDFs),
DURUM.md (working notes), caches and LaTeX build files.
Usage: pack.py [output.zip]   (default: teslim/BYM303_proje.zip)
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["README.md", "README_EN.md", "PROTOKOL.md", "requirements.txt", "pilot.py", "src", "results", "figures",
           "report/latex/main.tex", "report/latex/main.pdf", "report/latex/main_en.tex", "report/latex/main_en.pdf", "report/literatur_notlari.md"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints"}
SKIP_SUFFIX = {".pyc", ".tmp", ".log.tmp"}


def files():
    for item in INCLUDE:
        p = ROOT / item
        if p.is_file():
            yield p
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not SKIP_PARTS & set(f.parts) and f.suffix not in SKIP_SUFFIX:
                    yield f
        else:
            print(f"missing: {item}")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "teslim/BYM303_proje.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files():
            z.write(f, f.relative_to(ROOT).as_posix())
            n += 1
    print(f"{out}  {n} files  {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
