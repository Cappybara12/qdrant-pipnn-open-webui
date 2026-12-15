"""HNSW vs PiPNN graph build on SIFT-1M, Qdrant 1.20.1. Usage: python bench_sift.py [sizes...] --runs 3
Needs data/sift-128-euclidean.hdf5 from http://ann-benchmarks.com/sift-128-euclidean.hdf5"""
import argparse, json, os, re, statistics, subprocess, threading, time
from pathlib import Path

import h5py
import numpy as np
from qdrant_client import QdrantClient, models

HERE = Path(__file__).parent
IMAGE = os.environ.get("QDRANT_IMAGE", "qdrant/qdrant:v1.20.1")
TAG = os.environ.get("TAG", "")  # suffix for results/log files, so a rerun on another version keeps the old ones
NAME, PORT, COLL = "pipnn-bench", 6399, "bench"
EFS = [16, 32, 64, 128, 256]


def sh(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout + r.stderr


def start(pipnn):
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    sh("docker", "run", "-d", "--name", NAME, "-p", f"{PORT}:6333",
       "-e", "QDRANT__LOG_LEVEL=DEBUG",
       "-e", f"QDRANT__FEATURE_FLAGS__PIPNN_GRAPH_BUILDING={str(pipnn).lower()}", IMAGE)
    client = QdrantClient(url=f"http://localhost:{PORT}", timeout=120)
    for _ in range(60):
        try:
            client.get_collections()
            return client
        except Exception:
            time.sleep(1)
    raise RuntimeError("Qdrant did not start")


def mem_mib():
    out = sh("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", NAME).split("/")[0]
    n, unit = re.match(r"\s*([\d.]+)(\w+)", out).groups()
    return float(n) * {"GiB": 1024, "MiB": 1, "KiB": 1 / 1024}[unit]


def run(pipnn, train, queries, truth):
    client = start(pipnn)
    n = len(train)
    client.create_collection(
        COLL,
        vectors_config=models.VectorParams(size=train.shape[1], distance=models.Distance.EUCLID),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        # indexing off during upload so the build can be timed on its own
        optimizers_config=models.OptimizersConfigDiff(
            default_segment_number=1, max_segment_size=4_000_000, indexing_threshold=0),
    )
    client.upload_collection(COLL, vectors=train, ids=range(n), batch_size=1000, parallel=4, wait=True)
    while client.get_collection(COLL).status != models.CollectionStatus.GREEN:
        time.sleep(1)

    peak, done = [mem_mib()], threading.Event()
    def sample():
        while not done.is_set():
            peak.append(mem_mib())
    sampler = threading.Thread(target=sample)
    sampler.start()
    t0 = time.perf_counter()
    client.update_collection(COLL, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000))
    while True:
        info = client.get_collection(COLL)
        if info.status == models.CollectionStatus.GREEN and (info.indexed_vectors_count or 0) >= n:
            break
        if time.perf_counter() - t0 > 1800:
            raise RuntimeError(f"not indexed: {info.indexed_vectors_count}/{n}")
        time.sleep(0.2)
    build_s = time.perf_counter() - t0
    done.set()
    sampler.join()

    logs = sh("docker", "logs", NAME)
    (HERE / f"qdrant-{n}-{'pipnn' if pipnn else 'hnsw'}{TAG}.log").write_text(logs)
    used = "with PiPNN" in logs
    assert used == pipnn, f"asked pipnn={pipnn} but log says used={used}"

    sweep = []
    for ef in EFS:
        hits, lat = 0, []
        for q, gt in zip(queries, truth):
            t = time.perf_counter()
            res = client.query_points(COLL, query=q.tolist(), limit=10, with_payload=False,
                                      search_params=models.SearchParams(hnsw_ef=ef)).points
            lat.append((time.perf_counter() - t) * 1000)
            hits += len({p.id for p in res} & set(gt))
        sweep.append({"ef": ef, "recall@10": hits / (10 * len(queries)),
                      "p50_ms": statistics.median(lat), "p95_ms": float(np.percentile(lat, 95))})
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    return {"pipnn": pipnn, "n": n, "build_s": build_s, "peak_mem_mib": max(peak), "sweep": sweep}


def exact_top10(train, queries):
    # ground truth for a subset; the file's neighbours only hold for the full set
    sq = (train ** 2).sum(1)
    return [np.argpartition(sq - 2 * train @ q, 10)[:10].tolist() for q in queries]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes", nargs="*", type=int, default=[100_000, 1_000_000])
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    with h5py.File(HERE / "data/sift-128-euclidean.hdf5") as f:
        full, queries = f["train"][:], f["test"][:1000]
        full_truth = f["neighbors"][:1000, :10].tolist()
    # self-check: our brute force must agree with the dataset's published neighbours
    agree = np.mean([len(set(x) & set(y)) / 10 for x, y in zip(exact_top10(full, queries[:20]), full_truth[:20])])
    assert agree > 0.99, agree

    out = HERE / f"results{TAG}.json"
    results = []
    for size in a.sizes:
        train = full[:size]
        truth = full_truth if size >= len(full) else exact_top10(train, queries)
        for i in range(a.runs):
            for pipnn in (False, True):  # alternate so thermal drift hits both
                r = run(pipnn, train, queries, truth) | {"run": i}
                results.append(r)
                out.write_text(json.dumps(results, indent=1))
                s = r["sweep"][3]
                print(f"n={r['n']} {'pipnn' if pipnn else 'hnsw '} run={i} build={r['build_s']:.1f}s "
                      f"mem={r['peak_mem_mib']:.0f}MiB recall@10(ef=128)={s['recall@10']:.4f} p50={s['p50_ms']:.2f}ms",
                      flush=True)
