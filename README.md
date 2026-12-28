# Qdrant's PiPNN on a real app: Open WebUI + Wikipedia

Qdrant 1.20.1 added PiPNN, a new way to build its search index. I wanted to know if it helps a real app, so I loaded
part of Simple English Wikipedia into [Open WebUI](https://github.com/open-webui/open-webui), rebuilt the index with
the classic builder and with PiPNN, and timed both.

▶️ **Watch the video (7 min):** [Qdrant PiPNN vs HNSW: 2x Faster Indexing on a Real App](https://youtu.be/JKZWbN6MVQc)

▶️ **Follow-up on a cloud server (10 min):** [Qdrant's PiPNN Is 4x Faster. So Why Did I Only Get 2x?](https://youtu.be/Pw4mm5Q4PgM)

This is my own independent test, not an official Qdrant or Open WebUI project.

## Results

**Open WebUI knowledge base:** 172,358 chunks, 384 dimensions, Qdrant 1.20.3, middle of three rounds

| | Classic HNSW | PiPNN |
|---|---|---|
| Index rebuild | 21.6 s | **11.0 s** |
| Search accuracy (recall@10, ef=128) | 99.7% | 99.7% |

**SIFT benchmark:** 128 dimensions, Qdrant 1.20.1, middle of three runs

| Vectors | Classic HNSW | PiPNN | Recall@10 at ef=128 | Peak memory |
|---|---|---|---|---|
| 100,000 | 4.2 s | **2.6 s** | 99.7% → 99.8% | 520 → 676 MiB |
| 1 million | 76.7 s | **37.5 s** | 98.4% → 99.2% | 1.1 → 1.9 GiB |

**How to read this**

- About twice as fast on my MacBook Air (M5), with Qdrant in Docker. Qdrant reports 5 to 8 times on its own desktop
  machines, so your number will depend on your hardware. I haven't tested why mine is lower.
- The rebuild time covers everything until the collection is ready, not only the graph.
- The Mac wasn't idle. The first classic round took 55.6 s; using the middle result keeps that from skewing the table.
- PiPNN is experimental and off by default. It applies to segments of 30,000+ points with dense vectors, built from
  scratch, and it uses more memory while it builds.
- It speeds up Qdrant's indexing, not the embedding step.

## Turn PiPNN on

```bash
QDRANT__FEATURE_FLAGS__PIPNN_GRAPH_BUILDING=true
```

To check that it ran, set `QDRANT__LOG_LEVEL=DEBUG` and look for `Finish main graph in time ... with PiPNN`.

### Using Open WebUI? Two settings matter

- **`ENABLE_QDRANT_MULTITENANCY_MODE=false`**: by default, Open WebUI keeps all knowledge in one shared collection with
  no main graph, so PiPNN has nothing to build. With this off, each knowledge base gets its own collection.
  Changing it on an existing install means adding your documents again.
- **Function Calling = Legacy** (Settings > General > Advanced Parameters): small models such as Llama 3.2 3B often
  skip searching the knowledge base. Legacy mode searches on every question.

## Run it

You need Docker, Python 3.12 and [Ollama](https://ollama.com) for the chat part. Everything runs on your machine.

**1. Set up**

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d
```

**2. Get Wikipedia** (about 157 MB)

```bash
mkdir -p wiki
curl -L --fail -o wiki/simplewiki-20231101.parquet "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet"
python make_bundles.py
```

**3. Start Open WebUI** and leave it running

```bash
source env.sh classic && open-webui serve --port 8091
```

Open http://localhost:8091 and create the first account. It stays on your machine. Then copy
`test-account.example.json` to `test-account.json` and put that email and password in it.

**4. Load the knowledge base** in a second terminal. This is the slow part, because every chunk gets embedded:

```bash
source .venv/bin/activate
python ingest.py 8091 300
```

**5. Time the rebuild.** Use the knowledge base id that `ingest.py` printed:

```bash
python rebuild.py open-webui_<knowledge-base-id> 3
```

**6. Chat on the PiPNN index.** Stop Open WebUI, then start it on the other server:

```bash
ollama pull llama3.2:3b
source env.sh demo && open-webui serve --port 8091
```

### The SIFT benchmark

```bash
mkdir -p data
curl -L --fail -o data/sift-128-euclidean.hdf5 http://ann-benchmarks.com/sift-128-euclidean.hdf5
python bench_sift.py --runs 3
```

## What's inside

| File | What it does |
|---|---|
| `docker-compose.yml` | Two Qdrant servers; the only difference is the PiPNN flag |
| `env.sh` | Open WebUI settings for this test |
| `make_bundles.py` | Turns the Wikipedia dump into 1,000 text files |
| `ingest.py` | Uploads them through Open WebUI's own API |
| `rebuild.py` | Copies the knowledge base to both servers, then times the rebuild and checks accuracy |
| `bench_sift.py` | The 100,000 and 1 million vector benchmark |
| `results/` | Raw data behind the tables, plus the run shown in the video |

## Read more

- [PiPNN: Build Your Qdrant Index Up to 8x Faster](https://qdrant.tech/blog/pipnn-faster-index-builds/)
- [Faster Indexing at Scale with PiPNN](https://qdrant.tech/articles/faster-indexing-at-scale-with-pipnn/)
- [Qdrant 1.20.1 release notes](https://github.com/qdrant/qdrant/releases/tag/v1.20.1)

## License

MIT. Wikipedia text is not included here; it has its own license (CC BY-SA).
