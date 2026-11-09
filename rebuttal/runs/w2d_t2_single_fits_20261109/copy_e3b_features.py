#!/usr/bin/env python3
"""W2D stage A4 (CPU job on node08): byte-identical copies of E3b's released paired feature files for the rows reused by
W2D, into e3b_features/<domain>/ of this package.

node08 does not mount node09's scratch (checked in A1 62171), so the files are relayed through the login node, which
mounts it read-only: K parallel `ssh 172.16.0.2 python3 ~/spec_decode/rebuttal/w2d/e3b_sender.py <dir> k K` streams (the
sender must be byte-identical to this package's e3b_sender.py). Each stream is a tar whose last member MANIFEST.json carries
the sender-side size + sha256 of every file (hashed while read from node09); the receiver hashes the bytes it writes and
requires equality, and requires the received set to be exactly the 2 x N feature files of the reused rows.
Not resumable (a rerun re-receives every file). Writes node_reports/copy_e3b_<domain>.json.

  copy_e3b_features.py --domain {math,chat} [--streams K]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_w2d as c  # noqa: E402

LOGIN = "172.16.0.2"
SENDER_HOME = Path("/home/yashas.kotre/spec_decode/rebuttal/w2d/e3b_sender.py")


def receive(proc, dst: Path, got: dict, manifests: list, errors: list) -> None:
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as stream:
            for member in stream:
                f = stream.extractfile(member)
                if member.name == "MANIFEST.json":
                    import json
                    manifests.append(json.loads(f.read()))
                    continue
                if "/" in member.name or not member.name.endswith(".pt"):
                    raise RuntimeError(f"unexpected member {member.name}")
                h, n = hashlib.sha256(), 0
                tmp = dst / (member.name + ".tmp")
                with tmp.open("wb") as out:
                    for chunk in iter(lambda: f.read(8 << 20), b""):
                        h.update(chunk)
                        n += len(chunk)
                        out.write(chunk)
                if n != member.size:
                    raise RuntimeError(f"short member {member.name}")
                tmp.replace(dst / member.name)
                got[member.name] = [n, h.hexdigest()]
        if proc.wait() != 0:
            raise RuntimeError(f"sender exited {proc.returncode}")
    except Exception as error:  # noqa: BLE001
        errors.append(repr(error))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=c.DOMAINS)
    p.add_argument("--streams", type=int, default=3)
    a = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("requires a Slurm allocation")
    c.verify_pins()
    if c.sha(SENDER_HOME) != c.sha(HERE / "e3b_sender.py"):
        raise RuntimeError("login-node sender differs from this package's e3b_sender.py")
    cohort = c.read(HERE / "data/cohort.json")[a.domain]
    ids = [i for i, s in zip(cohort["ids"], cohort["source"]) if s == "e3b"]
    if len(ids) != c.E3B_COUNTS[a.domain] or cohort["e3b_contract"] != c.E3B_CONTRACTS[a.domain]:
        raise RuntimeError("unexpected reused rows")
    expected = {f"{c.stem(i)}_{side}.pt" for i in ids for side in ("target", "source")}
    src = c.E3B_NODE_FEATURES.format(domain=a.domain, key=c.E3B_CONTRACTS[a.domain])
    dst = c.HERE / "e3b_features" / a.domain
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    got, manifests, errors, threads = {}, [], [], []
    for k in range(a.streams):
        proc = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "Compression=no", LOGIN, "python3", str(SENDER_HOME),
                                 src, str(k), str(a.streams)], stdout=subprocess.PIPE)
        t = threading.Thread(target=receive, args=(proc, dst, got, manifests, errors))
        t.start()
        threads.append(t)
    while any(t.is_alive() for t in threads):
        time.sleep(60)
        print("received", len(got), "/", len(expected), round(sum(v[0] for v in got.values()) / 2**30, 1), "GiB",
              round(time.time() - t0), "s", flush=True)
    if errors:
        raise RuntimeError(f"stream errors: {errors}")
    sent = {}
    for m in manifests:
        sent.update(m)
    if len(manifests) != a.streams or set(sent) != expected or set(got) != expected:
        raise RuntimeError(f"file sets differ: sent {len(sent)} got {len(got)} expected {len(expected)}")
    bad = [n for n in expected if sent[n] != got[n] or (dst / n).stat().st_size != sent[n][0]]
    if bad:
        raise RuntimeError(f"{len(bad)} files differ from the sender's hashes, first {bad[:3]}")
    total = sum(v[0] for v in got.values())
    report = {"domain": a.domain, "complete": True, "files": len(got), "bytes": total, "seconds": round(time.time() - t0, 1),
              "source_dir": f"node09:{src}", "relay": f"login {LOGIN} e3b_sender.py sha {c.sha(SENDER_HOME)}",
              "dest_dir": str(dst), "e3b_contract": c.E3B_CONTRACTS[a.domain], "ids_sha256": c.digest(ids),
              "file_sha256": {n: v[1] for n, v in sorted(got.items())}}
    c.node_report(f"copy_e3b_{a.domain}.json", report)
    print("W2D_COPY_DONE", a.domain, len(got), "files", round(total / 2**30, 1), "GiB", report["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
