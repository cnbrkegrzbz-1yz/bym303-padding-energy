import sys, fitz
sys.stdout.reconfigure(encoding="utf-8")
for f in sys.argv[1:]:
    d = fitz.open(f)
    t = "\n".join(p.get_text() for p in d)
    open(f[:-4] + ".txt", "w", encoding="utf-8").write(t)
    print("=====", f, len(d), "sf\n", t[:2300])
