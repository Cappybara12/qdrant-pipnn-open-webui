"""Load the Simple Wikipedia bundles into an Open WebUI knowledge base through its own API.

  python ingest.py [port] [max_files]

Uploads each file without processing, then adds files to the knowledge base in batches, which is
where Open WebUI chunks and embeds them (once). Progress goes to stdout; safe to rerun: files
already in the knowledge base are skipped by name.
"""
import json, sys, time, uuid, urllib.request
from pathlib import Path

HERE = Path(__file__).parent
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8091
MAX = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
BASE = f"http://localhost:{PORT}"
KB_NAME = "Simple English Wikipedia"


def call(method, path, token=None, body=None, files=None, timeout=3600):
    h = {"Authorization": f"Bearer {token}"} if token else {}
    data = None
    if files:  # one multipart file field
        b = uuid.uuid4().hex
        name, content = files
        data = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
                f"Content-Type: text/plain\r\n\r\n").encode() + content + f"\r\n--{b}--\r\n".encode()
        h["Content-Type"] = f"multipart/form-data; boundary={b}"
    elif body is not None:
        data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
    req = urllib.request.Request(BASE + path, data, h, method=method)
    return json.load(urllib.request.urlopen(req, timeout=timeout))


acct = json.loads((HERE / "test-account.json").read_text())
token = call("POST", "/api/v1/auths/signin", body={"email": acct["email"], "password": acct["password"]})["token"]

kbs = call("GET", "/api/v1/knowledge/", token)
kbs = kbs.get("items", kbs) if isinstance(kbs, dict) else kbs
kb = next((k for k in kbs if k["name"] == KB_NAME), None) or call(
    "POST", "/api/v1/knowledge/create", token, {"name": KB_NAME, "description": "Simple English Wikipedia, 20231101 dump"})
have = {f["meta"]["name"] for f in (call("GET", f"/api/v1/knowledge/{kb['id']}", token).get("files") or [])}

todo = [p for p in sorted((HERE / "wiki/bundles").glob("*.txt")) if p.name not in have][:MAX]
print(f"knowledge {kb['id']}: {len(have)} files already in, {len(todo)} to add", flush=True)
t0 = time.time()
for i in range(0, len(todo), 10):
    batch = todo[i:i + 10]
    ids = [call("POST", "/api/v1/files/?process=true&process_in_background=false", token, files=(p.name, p.read_bytes()))["id"] for p in batch]
    call("POST", f"/api/v1/knowledge/{kb['id']}/files/batch/add", token, [{"file_id": x} for x in ids])
    done = i + len(batch)
    rate = done / (time.time() - t0)
    print(f"{done}/{len(todo)} files, {time.time() - t0:.0f}s, eta {(len(todo) - done) / rate / 60:.0f} min", flush=True)
print("done", flush=True)
