"""Minimal MP4 writer for many processes: each writes its encoded pieces straight into the final file, at whatever offset
is free, and the index written at the end puts them in order. Nothing is joined or copied afterwards."""
import os, struct, subprocess

START = 40                                     # ftyp (24) + 64-bit mdat header (16)


def nals(b):
    """Annex-B packet -> list of NAL units."""
    out, i = [], b.find(b"\0\0\1")
    while i >= 0:
        j = b.find(b"\0\0\1", i + 3)
        out.append(b[i + 3:] if j < 0 else b[i + 3:j].rstrip(b"\0")); i = j
    return out


def sample(pkt, codec):
    """-> (length-prefixed sample, is key frame, parameter sets found in it)."""
    data, key, ps = [], False, []
    for n in nals(pkt):
        t = (n[0] >> 1) & 63 if codec == "hevc" else n[0] & 31
        if t in ((32, 33, 34) if codec == "hevc" else (7, 8)):
            ps.append(n); continue
        key |= 16 <= t <= 21 if codec == "hevc" else t == 5
        data += [struct.pack(">I", len(n)), n]
    return b"".join(data), key, ps


def append(fd, end, data):
    """Reserve room at the end of the file (`end`: shared counter) and write there; returns the offset."""
    with end.get_lock():
        off = end.value; end.value += len(data)
    v, o = memoryview(data), off
    while v:
        k = os.pwrite(fd, v, o); v = v[k:]; o += k
    return off


def box(t, *p):
    d = b"".join(p); return struct.pack(">I", len(d) + 8) + t + d


def full(t, *p, v=0, f=0):
    return box(t, struct.pack(">I", v << 24 | f), *p)


def config(ps, codec):
    if codec == "h264":
        sps = [n for n in ps if n[0] & 31 == 7]; pps = [n for n in ps if n[0] & 31 == 8]; s = sps[0]
        d = bytes([1, s[1], s[2], s[3], 0xFF, 0xE0 | len(sps)]) + b"".join(struct.pack(">H", len(n)) + n for n in sps)
        d += bytes([len(pps)]) + b"".join(struct.pack(">H", len(n)) + n for n in pps)
        return box(b"avcC", d + (bytes([0xFD, 0xF8, 0xF8, 0]) if s[1] in (100, 110, 122, 144) else b""))
    kind = lambda n: (n[0] >> 1) & 63
    s = next(n for n in ps if kind(n) == 33).replace(b"\0\0\3", b"\0\0")      # emulation prevention removed
    d = b"\1" + s[3:15] + struct.pack(">HBBBBHBB", 0xF000, 0xFC, 0xFD, 0xF8, 0xF8, 0, (((s[2] >> 1) & 7) + 1) << 3 | (s[2] & 1) << 2 | 3, 3)
    for t in (32, 33, 34):
        g = [n for n in ps if kind(n) == t]
        d += struct.pack(">BH", 0x80 | t, len(g)) + b"".join(struct.pack(">H", len(n)) + n for n in g)
    return box(b"hvcC", d)


def full_range(ps, codec, idr):
    """Mark the stream as full range (0..255) inside the parameter sets, which is where decoders look."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-f", codec, "-i", "-", "-c", "copy", "-bsf:v", f"{codec}_metadata=video_full_range_flag=1",
                        "-f", codec, "-"], input=idr, capture_output=True, check=True).stdout
    new = sample(r, codec)[2]; assert len(new) == len(ps), "parameter sets changed count"
    return new


def finish(fd, end, pieces, ps, codec, w, h, rate):
    """pieces in play order: (offset, sample sizes, key flags)."""
    num, den = (int(x) for x in rate.split("/")); sizes = [s for p in pieces for s in p[1]]; keys = [k for p in pieces for k in p[2]]
    n = len(sizes); dur = n * den; ms = round(dur * 1000 / num); u = lambda *a: struct.pack(f">{len(a)}I", *a)
    mat = u(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000)
    entry = box(b"hvc1" if codec == "hevc" else b"avc1", bytes(6), struct.pack(">H", 1), bytes(16), struct.pack(">HH", w, h),
                u(0x480000, 0x480000, 0), struct.pack(">H", 1), bytes(32), struct.pack(">Hh", 24, -1), config(ps, codec))
    sync = [i + 1 for i, k in enumerate(keys) if k]
    stbl = box(b"stbl", full(b"stsd", u(1), entry), full(b"stts", u(1, n, den)), full(b"stss", u(len(sync), *sync)),
               full(b"stsc", u(len(pieces)), b"".join(u(i + 1, len(p[1]), 1) for i, p in enumerate(pieces))),
               full(b"stsz", u(0, n, *sizes)), full(b"co64", u(len(pieces)), struct.pack(f">{len(pieces)}Q", *(p[0] for p in pieces))))
    minf = box(b"minf", full(b"vmhd", bytes(8), f=1), box(b"dinf", full(b"dref", u(1), full(b"url ", f=1))), stbl)
    mdia = box(b"mdia", full(b"mdhd", struct.pack(">QQIQHH", 0, 0, num, dur, 0x55C4, 0), v=1),
               full(b"hdlr", u(0), b"vide", bytes(12), b"video\0"), minf)
    trak = box(b"trak", full(b"tkhd", u(0, 0, 1, 0, ms), bytes(16), mat, u(w << 16, h << 16), f=3), mdia)
    moov = box(b"moov", full(b"mvhd", u(0, 0, 1000, ms, 0x10000), struct.pack(">H", 0x100), bytes(10), mat, bytes(24), u(2)), trak)
    os.pwrite(fd, box(b"ftyp", b"isom", u(512), b"isom", b"mp42") + struct.pack(">I4sQ", 1, b"mdat", end - START + 16), 0)
    os.pwrite(fd, moov, end)
