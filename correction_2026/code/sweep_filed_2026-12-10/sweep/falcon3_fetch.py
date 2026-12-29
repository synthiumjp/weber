"""Falcon3 base 1B/3B/7B/10B: Hub metadata + config/tokenizer/README files ONLY (no weights), unauthenticated.
Never reads or sends a token (plain urllib, no huggingface_hub). Each repo goes into its own NEW empty directory under OUT.
Usage (run with `env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -I falcon3_fetch.py OUT_DIR`).
Writes OUT_DIR/falcon3_meta.json: per repo commit sha, licence, weight files with size and LFS sha256, total weight bytes, dtype counts, base_model fields of the card."""
import json, os, sys, urllib.request, hashlib
REPOS = ["tiiuae/Falcon3-1B-Base", "tiiuae/Falcon3-3B-Base", "tiiuae/Falcon3-7B-Base", "tiiuae/Falcon3-10B-Base"]
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "special_tokens_map.json", "README.md"]
def get(url, limit=200 * 2**20):
    req = urllib.request.Request(url, headers={"User-Agent": "scale-sweep-meta/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read(limit + 1)
    if len(b) > limit: raise RuntimeError("file larger than limit: " + url)
    return b
def main(out):
    os.makedirs(out, exist_ok=True)
    meta = {}
    for repo in REPOS:
        d = os.path.join(out, repo.replace("/", "__"))
        os.mkdir(d)                                              # fails if it exists: always a new empty directory
        info = json.loads(get(f"https://huggingface.co/api/models/{repo}?blobs=true"))
        sha = info["sha"]; sib = info["siblings"]
        w = [s for s in sib if s["rfilename"].endswith(".safetensors")]
        rec = dict(sha=sha, license=info.get("cardData", {}).get("license"), license_name=info.get("cardData", {}).get("license_name"), license_link=info.get("cardData", {}).get("license_link"),
                   gated=info.get("gated"), last_modified=info.get("lastModified"), tags=info.get("tags"), base_model=info.get("cardData", {}).get("base_model"),
                   safetensors=info.get("safetensors"), weight_files=[dict(name=s["rfilename"], size=s["size"], sha256=(s.get("lfs") or {}).get("sha256")) for s in w],
                   weight_bytes=sum(s["size"] for s in w), other_files=[dict(name=s["rfilename"], size=s["size"], blob_id=s["blobId"]) for s in sib if not s["rfilename"].endswith(".safetensors")], fetched={})
        if any(f["sha256"] is None for f in rec["weight_files"]): raise RuntimeError(repo + ": a weight file has no LFS sha256")
        for fn in FILES:
            if not any(s["rfilename"] == fn for s in sib): continue
            b = get(f"https://huggingface.co/{repo}/resolve/{sha}/{fn}")          # pinned to the commit sha
            open(os.path.join(d, fn), "wb").write(b); rec["fetched"][fn] = hashlib.sha256(b).hexdigest()
        meta[repo] = rec
        print(repo, sha, round(rec["weight_bytes"] / 1e9, 2), "GB", [f["name"] for f in rec["weight_files"]])
    json.dump(meta, open(os.path.join(out, "falcon3_meta.json"), "w"), indent=1)
if __name__ == "__main__":
    main(sys.argv[1])
