"""Minimal GCS client for the group bucket, using the short-lived token from `ece661 bucket --token`
(no gcloud needed on the laptop). The token is kept in memory only and never printed.

    python scripts/bucket.py ls  kuo/ece661-diffusion/runs/eps_cosine/
    python scripts/bucket.py get kuo/ece661-diffusion/checkpoints/eps_cosine/latest.pt checkpoints/eps_cosine/latest.pt
    python scripts/bucket.py put local.png kuo/ece661-diffusion/samples/x.png
"""
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ECE = os.path.join(REPO, ".venv", "Scripts", "ece661.exe") if os.name == "nt" else "ece661"
API = "https://storage.googleapis.com/storage/v1/b/{b}/o"
UPLOAD = "https://storage.googleapis.com/upload/storage/v1/b/{b}/o?uploadType=media&name={n}"


def _auth():
    d = json.loads(subprocess.run([ECE, "bucket", "--token"], capture_output=True, text=True, check=True).stdout)
    return d["bucket"].replace("gs://", ""), d["access_token"]


def _req(url, token, data=None, method=None, headers=None):
    h = {"Authorization": "Bearer " + token}
    h.update(headers or {})
    return urllib.request.urlopen(urllib.request.Request(url, data=data, method=method, headers=h), timeout=600)


def ls(prefix):
    b, tok = _auth()
    url = API.format(b=b) + "?prefix=" + urllib.parse.quote(prefix, safe="") + "&fields=items(name,size,updated),nextPageToken"
    items, page = [], None
    while True:
        u = url + (f"&pageToken={page}" if page else "")
        d = json.load(_req(u, tok))
        items += d.get("items", [])
        page = d.get("nextPageToken")
        if not page:
            break
    for it in items:
        print(f"{int(it.get('size', 0)):>12d}  {it.get('updated', '')[:19]}  {it['name']}")
    return items


def get(obj, dest):
    b, tok = _auth()
    url = API.format(b=b) + "/" + urllib.parse.quote(obj, safe="") + "?alt=media"
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    tmp = dest + ".part"
    with _req(url, tok) as r, open(tmp, "wb") as f:
        n = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk); n += len(chunk)
    os.replace(tmp, dest)
    print(f"got {obj} -> {dest} ({n/1e6:.1f} MB)")


def put(src, obj):
    b, tok = _auth()
    with open(src, "rb") as f:
        data = f.read()
    _req(UPLOAD.format(b=b, n=urllib.parse.quote(obj, safe="")), tok, data=data, method="POST",
         headers={"Content-Type": "application/octet-stream"}).read()
    print(f"put {src} -> {obj} ({len(data)/1e6:.1f} MB)")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    {"ls": ls, "get": get, "put": put}[cmd](*args)
