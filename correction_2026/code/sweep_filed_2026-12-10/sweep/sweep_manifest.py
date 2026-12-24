#!/usr/bin/env python
"""Hash manifests for the sweep (pattern of study1 EXTRACTION_MANIFEST_20261206.sha256: `sha256  relative/path`, sorted, one file per line).
  python -I sweep_manifest.py write ROOT OUT.sha256 [--extra "label=sha256" ...]     all regular files under ROOT (not following links), plus comment lines
  python -I sweep_manifest.py verify MANIFEST ROOT                                    exit 1 on any missing / changed / extra file
  python -I sweep_manifest.py code OUT.sha256 FILE...                                 manifest of the (frozen) code files by absolute path
The orchestrator writes the extraction manifest BEFORE any analysis reads the states, then marks it read-only (hash-before-analysis, plan 9.4)."""
import hashlib, os, sys, time

def sha256_file(p, block=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(block)
            if not b: break
            h.update(b)
    return h.hexdigest()

def walk(root):
    out = []
    for d, dn, fn in os.walk(root, followlinks=False):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(d, f)
            if os.path.islink(p) or not os.path.isfile(p): continue
            out.append(os.path.relpath(p, root))
    return sorted(out)

def write(root, out, extra=()):
    lines = [f"# manifest {time.strftime('%Y-%m-%dT%H:%M:%S%z')} root={os.path.basename(os.path.abspath(root))}"] + [f"# {e}" for e in extra]
    for rel in walk(root): lines.append(f"{sha256_file(os.path.join(root, rel))}  {rel}")
    tmp = out + ".tmp"; open(tmp, "w").write("\n".join(lines) + "\n"); os.replace(tmp, out); return len(lines)

def read(manifest):
    d = {}
    for l in open(manifest):
        if l.startswith("#") or not l.strip(): continue
        h, rel = l.rstrip("\n").split("  ", 1); d[rel] = h
    return d

def verify(manifest, root):
    want = read(manifest); have = set(walk(root)); P = []
    for rel, h in want.items():
        p = os.path.join(root, rel)
        if not os.path.isfile(p): P.append(f"missing {rel}")
        elif sha256_file(p) != h: P.append(f"changed {rel}")
    for rel in sorted(have - set(want)): P.append(f"extra {rel}")
    return P

def code(out, files):
    open(out, "w").write("\n".join(f"{sha256_file(f)}  {os.path.abspath(f)}" for f in files) + "\n")

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "write":
        ex = [a for a in sys.argv[4:]]; print(write(sys.argv[2], sys.argv[3], ex), "lines")
    elif c == "verify":
        p = verify(sys.argv[2], sys.argv[3]); print("OK" if not p else "\n".join(p)); sys.exit(1 if p else 0)
    elif c == "code":
        code(sys.argv[2], sys.argv[3:])
