#!/usr/bin/env python3
"""W2D relay sender (runs on the Turing LOGIN node, stdlib only, read-only): streams the files of one E3b feature directory
(node09 scratch, mounted read-only on the login node) as an uncompressed tar on stdout, hashing every file while it is read;
the last member MANIFEST.json maps name -> [bytes, sha256]. Used by copy_e3b_features.py (node08 job) over ssh, because
node08 does not mount node09's scratch.

  python3 e3b_sender.py <source dir> <stream k> <streams K>      (files sorted by name, every K-th from k)
"""
import hashlib
import io
import json
import os
import sys
import tarfile


class Hashing(object):
    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, k=-1):
        b = self.f.read(k)
        self.h.update(b)
        self.n += len(b)
        return b


def main():
    src, k, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    names = sorted(n for n in os.listdir(src) if n.endswith(".pt"))[k::K]
    out = tarfile.open(fileobj=sys.stdout.buffer, mode="w|", format=tarfile.PAX_FORMAT)
    manifest = {}
    for name in names:
        path = os.path.join(src, name)
        st = os.stat(path)
        info = tarfile.TarInfo(name)
        info.size, info.mtime, info.mode = st.st_size, int(st.st_mtime), 0o644
        with open(path, "rb") as f:
            w = Hashing(f)
            out.addfile(info, w)
        if w.n != st.st_size:
            raise SystemExit("short read " + path)
        manifest[name] = [st.st_size, w.h.hexdigest()]
    data = json.dumps(manifest).encode()
    info = tarfile.TarInfo("MANIFEST.json")
    info.size = len(data)
    out.addfile(info, io.BytesIO(data))
    out.close()
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
