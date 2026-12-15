# Open WebUI on Qdrant, local only. Usage: source env.sh classic|demo
# classic = Open WebUI on the classic server; demo = the same app and data, pointed at the PiPNN server
N=$1; case $N in classic) QP=6401;; demo) QP=6402;; *) echo "classic or demo"; return 1;; esac
D=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
export DATA_DIR=$D/data WEBUI_SECRET_KEY=local-test-only-secret PORT=8091
export VECTOR_DB=qdrant QDRANT_URI=http://localhost:$QP ENABLE_QDRANT_MULTITENANCY_MODE=false  # one collection per knowledge base: multitenancy mode (m=0) skips the main graph, so PiPNN never runs
# Open WebUI's default embedding model (sentence-transformers on the Mac GPU)
export RAG_EMBEDDING_ENGINE= RAG_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 RAG_EMBEDDING_BATCH_SIZE=128
export ENABLE_PERSISTENT_CONFIG=False
export ENABLE_OLLAMA_API=True OLLAMA_BASE_URL=http://localhost:11434 ENABLE_OPENAI_API=False
export RAG_EMBEDDING_MODEL_AUTO_UPDATE=False SCARF_NO_ANALYTICS=true DO_NOT_TRACK=true ANONYMIZED_TELEMETRY=false
export ENABLE_VERSION_UPDATE_CHECK=False GLOBAL_LOG_LEVEL=INFO UVICORN_WORKERS=1 FROM_INIT_PY=true
mkdir -p $DATA_DIR
