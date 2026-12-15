"""Turn Simple English Wikipedia into 1,000 plain-text files, so Open WebUI takes them like normal uploads.

  python make_bundles.py

Needs wiki/simplewiki-20231101.parquet (see the README).
"""
from pathlib import Path
import pyarrow.parquet as pq

WIKI = Path(__file__).parent / "wiki"
out = WIKI / "bundles"
out.mkdir(exist_ok=True)
t = pq.read_table(WIKI / "simplewiki-20231101.parquet", columns=["title", "text"])
titles, texts = t.column("title").to_pylist(), t.column("text").to_pylist()
n, per = len(titles), -(-len(titles) // 1000)
for b in range(1000):
    rows = range(b * per, min(n, (b + 1) * per))
    (out / f"simplewiki-{b:04d}.txt").write_text("\n\n".join(f"# {titles[i]}\n\n{texts[i]}" for i in rows))
print(f"{n} articles in {len(list(out.glob('*.txt')))} files")
