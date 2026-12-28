"""Time how long Qdrant takes to rebuild an Open WebUI knowledge base's index: classic HNSW vs PiPNN.

  python rebuild.py <kb_collection> [runs]

Copies the knowledge collection Open WebUI built on the classic server (:6401), vectors and
payloads as they are, into a fresh collection on each server with indexing paused, then turns
indexing on and times until the collection is green. This is what happens when you move a
knowledge base to a new Qdrant server or change its HNSW settings. Embedding is not part of it.
Runs alternate classic/PiPNN so drift hits both. Results go to rebuild-results.json.
"""
import json, os, re, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
from qdrant_client import QdrantClient, models

HERE = Path(__file__).parent
SRC = sys.argv[1]
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
SERVERS = {"classic": ("http://localhost:6401", "owui-q-classic"), "pipnn": ("http://localhost:6402", "owui-q-pipnn")}
src = QdrantClient(url=SERVERS["classic"][0], check_compatibility=False, timeout=600)
info = src.get_collection(SRC)
params, hnsw = info.config.params.vectors, info.config.hnsw_config
# 0 means "derive the segment count from this machine's CPU count", which makes a rerun on
# other hardware incomparable; pin the layout the source collection actually has
segments = info.config.optimizer_config.default_segment_number or info.segments_count

# read the knowledge base once
ids, pages, pays, off = [], [], [], None
while True:
    pts, off = src.scroll(SRC, limit=5000, offset=off, with_vectors=True, with_payload=True)
    ids += [p.id for p in pts]; pays += [p.payload for p in pts]
    pages.append(np.asarray([p.vector for p in pts], dtype=np.float32))
    if off is None:
        break
n = len(ids)
assert n == info.points_count, (n, info.points_count)
print(f"{SRC}: {n} points, {params.size}-dim, m={hnsw.m}, ef_construct={hnsw.ef_construct}, segments={segments}",
      flush=True)

# 200 real chunks as queries; exact neighbours by brute force for recall
V = np.vstack(pages); del pages
X = V / np.linalg.norm(V, axis=1, keepdims=True)
rng = np.random.default_rng(0)
qi = rng.choice(n, 200, replace=False)
truth = [set(np.asarray(ids, dtype=object)[np.argpartition(-(X @ X[i]), 10)[:10]]) for i in qi]

GRAPH_RE = re.compile(r"Finish main graph in time ([\d.]+)(ns|µs|us|ms|s) with (\w+)")
UNITS = {"ns": 1e-9, "µs": 1e-6, "us": 1e-6, "ms": 1e-3, "s": 1.0}


def graph_times(lines):
    """Build time of every main-graph segment in the log window, in seconds."""
    out = []
    for line in lines:
        m = GRAPH_RE.search(line)
        if m:
            out.append(float(m.group(1)) * UNITS[m.group(2)])
    return out


def run(name):
    url, container = SERVERS[name]
    c = QdrantClient(url=url, check_compatibility=False, timeout=600)
    dst = SRC if name == "pipnn" else SRC + "-rebuild"  # pipnn copy keeps Open WebUI's name, so the app can use it
    if c.collection_exists(dst):
        c.delete_collection(dst)
    c.create_collection(dst, vectors_config=models.VectorParams(size=params.size, distance=params.distance),
                        hnsw_config=models.HnswConfigDiff(m=hnsw.m, ef_construct=hnsw.ef_construct),
                        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0,
                                                                       default_segment_number=segments))
    # Open WebUI creates these two keyword payload indexes on every collection it owns
    # (open_webui/retrieval/vector/dbs/qdrant.py, _create_collection), so a real migration
    # pays for them; without them the timed rebuild is missing that work
    for field in ("metadata.hash", "metadata.file_id"):
        c.create_payload_index(dst, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
    for i in range(0, n, 1000):
        c.upsert(dst, models.Batch(ids=ids[i:i + 1000], vectors=V[i:i + 1000], payloads=pays[i:i + 1000]), wait=True)
    # RFC3339 UTC: docker reads a zone-less timestamp as local time, which on a non-UTC host
    # pushes the window into the past and lets old "Finish main graph" lines back in
    since = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.perf_counter()
    c.update_collection(dst, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000))
    while True:
        ci = c.get_collection(dst)
        if ci.status == models.CollectionStatus.GREEN and (ci.indexed_vectors_count or 0) >= n:
            break
        time.sleep(0.2)
    build = time.perf_counter() - t0
    logs = subprocess.run(["docker", "logs", "--since", since, container], capture_output=True, text=True)
    graph = [l for l in (logs.stdout + logs.stderr).splitlines() if "Finish main graph" in l]
    # an empty log used to satisfy the classic side: all() is True over nothing, so used was
    # False and the assertion passed without a single graph line
    assert graph, f"{name}: no 'Finish main graph' line since {since}; the rebuild did not log a build"
    # take the builder from the log line rather than from how it was switched on: the 1.20.x
    # feature flag and 1.21's indexing_algorithm both end up naming the builder here
    expected = "PiPNN" if name == "pipnn" else "HNSW"
    builders = {m.group(3) for m in (GRAPH_RE.search(l) for l in graph) if m}
    assert builders == {expected}, f"{name}: expected {expected} graph builds, log says {graph[:2]}"
    hits = sum(len({p.id for p in c.query_points(dst, query=V[i].tolist(), limit=10, with_payload=False,
                                                 search_params=models.SearchParams(hnsw_ef=128)).points} & t)
               for i, t in zip(qi, truth))
    times = graph_times(graph)
    # one graph build per segment: the sum is the graph work, build_s is the whole rebuild
    return {"builder": name, "points": n, "build_s": build, "recall@10": hits / 2000,
            "default_segment_number": segments,
            "graph_segments": len(times), "segment_build_s": times, "graph_total_s": sum(times),
            "graph_log": graph[-1][-90:]}


out, results = HERE / os.environ.get("OUT", "rebuild-results.json"), []
for r in range(RUNS):
    for name in ("classic", "pipnn"):
        res = run(name) | {"run": r}
        results.append(res)
        out.write_text(json.dumps(results, indent=1))
        print(f"run {r} {name:7s} build={res['build_s']:.1f}s recall@10={res['recall@10']:.3f}", flush=True)
for name in ("classic", "pipnn"):
    xs = [x for x in results if x["builder"] == name]
    print(f"{name:7s} median build {statistics.median(x['build_s'] for x in xs):.1f}s, "
          f"recall@10 {statistics.median(x['recall@10'] for x in xs):.3f}")
