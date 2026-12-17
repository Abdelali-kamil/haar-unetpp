#!/usr/bin/env python3
"""Download the OpenNeuro ds007045 v2.0.1 files used in this study (derivatives/processing, derivatives/segmentation,
metadata) from the public OpenNeuro S3 bucket, with N parallel connections. Writes MANIFEST.tsv (key, size, sha256) and
DOWNLOAD_DONE into the output folder. Usage: python scripts/data/download_ds007045.py [N_CONNECTIONS]
Output folder: $DS007045_RAW (default data/ds007045_raw)."""
import urllib.request, urllib.parse, re, os, hashlib, sys, time, subprocess, concurrent.futures as cf
B = "https://s3.amazonaws.com/openneuro.org"; ROOT = os.environ.get("DS007045_RAW", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "ds007045_raw"))
WANT = ("ds007045/derivatives/processing/", "ds007045/derivatives/segmentation/", "ds007045/dataset_description.json",
        "ds007045/participants.tsv", "ds007045/participants.json", "ds007045/README", "ds007045/CHANGES")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
def get(u, t): return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl"}), timeout=t)
def listing():
    out, tok = [], None
    while True:
        q = {"list-type": "2", "prefix": "ds007045/", "max-keys": "1000"}
        if tok: q["continuation-token"] = tok
        x = get(B + "?" + urllib.parse.urlencode(q), 120).read().decode()
        out += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x, re.S)]
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m: return out
        tok = m.group(1)
def fetch(ks):
    # curl, not urllib: on this server one curl connection reached ~1.3 MB/s while 12 urllib connections reached ~0.09 MB/s
    k, s = ks; dst = os.path.join(ROOT, k); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == s: return k, "skip"
    tmp = dst + ".part"
    for att in range(8):
        r = subprocess.run(["curl", "-sS", "--fail", "--connect-timeout", "30", "--speed-limit", "2000", "--speed-time", "60",
                            "-o", tmp, B + "/" + urllib.parse.quote(k)], capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) == s: os.replace(tmp, dst); return k, "ok"
        print(f"retry {att+1} {k}: rc={r.returncode} {r.stderr.strip()[:120]}", flush=True); time.sleep(5 * (att + 1))
    return k, "FAILED"
L = [(k, s) for k, s in listing() if k.startswith(WANT)]
print(f"{time.strftime('%F %T')} {len(L)} files, {sum(s for _, s in L)/1e9:.2f} GB, {N} connections", flush=True)
bad, n = [], 0
with cf.ThreadPoolExecutor(N) as ex:
    for k, st in ex.map(fetch, L):
        n += 1
        if st == "FAILED": bad.append(k)
        if n % 50 == 0: print(f"{time.strftime('%F %T')} {n}/{len(L)}", flush=True)
if bad: sys.exit(f"FAILED {len(bad)} files, e.g. {bad[:3]} - rerun to resume")
man = [(k, s, hashlib.sha256(open(os.path.join(ROOT, k), "rb").read()).hexdigest()) for k, s in L]
with open(os.path.join(os.path.dirname(ROOT), "MANIFEST.tsv"), "w") as f:
    f.write("key\tsize\tsha256\n"); f.writelines(f"{k}\t{s}\t{h}\n" for k, s, h in man)
open(os.path.join(os.path.dirname(ROOT), "DOWNLOAD_DONE"), "w").write(time.strftime("%F %T") + "\n"); print("done", flush=True)
