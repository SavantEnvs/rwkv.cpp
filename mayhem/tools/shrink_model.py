#!/usr/bin/env python3
"""Shrink an FP16/FP32 rwkv.cpp model file into a small fuzzing seed.

libFuzzer (and Mayhem) cap input size (libFuzzer: 1 MiB by default), so upstream's
tests/tiny-rwkv-*.bin models (0.6-1.7 MB) are truncated and never load. This keeps only
the first N layers and slices selected dimensions (e.g. vocab 256 -> 32, FFN 256 -> 32),
keeping the leading elements of each tensor, so the result is a valid, much smaller model
of the same architecture.

usage: shrink_model.py IN OUT --layers 1 --map 256:32 [--map 128:32 --embed 32] [--vocab 32]
"""
import argparse, struct

p = argparse.ArgumentParser()
p.add_argument("inp"); p.add_argument("out")
p.add_argument("--layers", type=int, default=1)
p.add_argument("--map", action="append", default=[], help="OLD:NEW dimension substitution")
p.add_argument("--vocab", type=int); p.add_argument("--embed", type=int)
a = p.parse_args()
dmap = {int(k): int(v) for k, v in (m.split(":") for m in a.map)}

d = open(a.inp, "rb").read()
magic, ver, n_vocab, n_embed, n_layer, dtype = struct.unpack_from("<6I", d, 0)
out = bytearray(struct.pack("<6I", magic, ver, a.vocab or n_vocab, a.embed or n_embed,
                            min(a.layers, n_layer), dtype))
esz = {0: 4, 1: 2}
o = 24
while o < len(d):
    dc, kl, t = struct.unpack_from("<3I", d, o); o += 12
    shape = list(struct.unpack_from("<%dI" % dc, d, o)); o += 4 * dc
    name = d[o:o + kl]; o += kl
    if t not in esz:
        raise SystemExit("only FP32/FP16 input models are supported")
    s = shape + [1] * (3 - dc)
    n = s[0] * s[1] * s[2] * esz[t]
    data = d[o:o + n]; o += n
    nm = name.decode()
    if nm.startswith("blocks.") and int(nm.split(".")[1]) >= a.layers:
        continue
    ns = [dmap.get(x, x) for x in s]
    e = esz[t]
    buf = bytearray()
    for i2 in range(ns[2]):
        for i1 in range(ns[1]):
            off = ((i2 * s[1]) + i1) * s[0] * e
            buf += data[off:off + ns[0] * e]
    out += struct.pack("<3I", dc, kl, t) + struct.pack("<%dI" % dc, *ns[:dc]) + name + buf
open(a.out, "wb").write(out)
