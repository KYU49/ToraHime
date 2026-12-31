#!/usr/bin/env python3
"""Build compact MTSMDICT v3 block-deflated dictionary (`lexicon_lite.dict`) from full `lexicon.dict` (v2).

Uses the verified Compact-M+kata recipe (~6.65 MiB on-disk, random-access front-coded
128-reading blocks compressed with raw RFC1951 DEFLATE):
- Pure hiragana (+ 'ー') readings, max length 10 chars
- Mozc entries: cost <= 6800 (+1500 boost for 1-2 char readings), max 10/reading
- Sudachi entries: cost <= 7500 (or <= 9500 for pure katakana surfaces with reading <= 7), max 4/reading
- Skips readings or surfaces longer than 255 UTF-8 bytes
"""

import argparse
import os
import struct
import zlib

MAGIC = b"MTSMDICT"
HEADER_LEN = 64


def is_pure_kana(s: str) -> bool:
    return bool(s) and all((0x3041 <= ord(c) <= 0x3096 or c == "ー") for c in s)


def is_pure_katakana(s: str) -> bool:
    return bool(s) and all((0x30A1 <= ord(c) <= 0x30FA or c == "ー") for c in s)


def build_v3(
    src_path: str,
    dst_path: str,
    mozc_cut: int = 6800,
    sud_cut: int = 7500,
    kata_cut: int = 9500,
    max_mozc: int = 10,
    max_sud: int = 4,
    max_rlen: int = 10,
    block_size: int = 128,
) -> tuple[int, int, int, int]:
    with open(src_path, "rb") as f:
        data = f.read()

    if len(data) < HEADER_LEN or data[:8] != MAGIC:
        raise ValueError(f"{src_path}: invalid MTSMDICT magic")
    ver, top_n, _max_span, readings, surfaces, entries, r_len, s_len = struct.unpack_from("<8I", data, 8)
    if ver not in (1, 2):
        raise ValueError(f"{src_path}: expected v1/v2 input, got v{ver}")

    at = HEADER_LEN
    r_off_at = at; at += 4 * (readings + 1)
    e_st_at = at; at += 4 * (readings + 1)
    s_st_at = at; at += 4 * readings
    ent_at = at; at += 8 * entries
    surf_off_at = at; at += 4 * (surfaces + 1)
    r_blob_at = at; at += ((r_len + 3) // 4) * 4
    s_blob_at = at

    r_offs = struct.unpack_from(f"<{readings + 1}I", data, r_off_at)
    e_starts = struct.unpack_from(f"<{readings + 1}I", data, e_st_at)
    s_starts = struct.unpack_from(f"<{readings}I", data, s_st_at)
    s_offs = struct.unpack_from(f"<{surfaces + 1}I", data, surf_off_at)

    items: list[tuple[bytes, list[tuple[bytes, int]], list[tuple[bytes, int]]]] = []
    total_entries = 0

    for i in range(readings):
        rb = data[r_blob_at + r_offs[i] : r_blob_at + r_offs[i + 1]]
        if not rb or len(rb) > 255:
            continue
        r_str = rb.decode("utf-8", "ignore")
        if len(r_str) > max_rlen or not is_pure_kana(r_str):
            continue

        a, b, c = e_starts[i], s_starts[i], e_starts[i + 1]
        m_cut = mozc_cut + (1500 if len(r_str) <= 2 else 0)
        ml: list[tuple[bytes, int]] = []
        for idx in range(a, b):
            sid, cost = struct.unpack_from("<Ii", data, ent_at + idx * 8)
            if cost <= m_cut:
                sb = data[s_blob_at + s_offs[sid] : s_blob_at + s_offs[sid + 1]]
                if sb and len(sb) <= 255:
                    ml.append((sb, max(-32768, min(32767, cost))))
                    if len(ml) >= max_mozc:
                        break

        sl: list[tuple[bytes, int]] = []
        for idx in range(b, c):
            sid, cost = struct.unpack_from("<Ii", data, ent_at + idx * 8)
            sb = data[s_blob_at + s_offs[sid] : s_blob_at + s_offs[sid + 1]]
            if not sb or len(sb) > 255:
                continue
            s_str = sb.decode("utf-8", "ignore")
            eff_cut = kata_cut if is_pure_katakana(s_str) and len(r_str) <= 7 else sud_cut
            if cost <= eff_cut:
                sl.append((sb, max(-32768, min(32767, cost))))
                if len(sl) >= max_sud:
                    break

        if ml or sl:
            items.append((rb, ml, sl))
            total_entries += len(ml) + len(sl)

    # Ensure strictly ascending byte order for binary search.
    items.sort(key=lambda x: x[0])

    n_blocks = (len(items) + block_size - 1) // block_size
    key_offs = [0]
    keys_blob = bytearray()
    data_offs = [0]
    blocks_blob = bytearray()

    for bi in range(n_blocks):
        chunk = items[bi * block_size : (bi + 1) * block_size]
        keys_blob.extend(chunk[0][0])
        key_offs.append(len(keys_blob))

        raw = bytearray()
        prev_r = b""
        for rb, ml, sl in chunk:
            lcp = 0
            lim = min(len(prev_r), len(rb), 255)
            while lcp < lim and prev_r[lcp] == rb[lcp]:
                lcp += 1
            suf = rb[lcp:]
            raw.append(lcp)
            raw.append(len(suf))
            raw.extend(suf)
            raw.append(len(ml))
            raw.append(len(sl))
            for sb, cost in ml:
                raw.append(len(sb))
                raw.extend(sb)
                raw.extend(struct.pack("<h", cost))
            for sb, cost in sl:
                raw.append(len(sb))
                raw.extend(sb)
                raw.extend(struct.pack("<h", cost))
            prev_r = rb

        comp = zlib.compress(bytes(raw), 9)[2:-4]  # raw RFC1951 deflate stream
        blocks_blob.extend(comp)
        data_offs.append(len(blocks_blob))

    index_blob = bytearray()
    index_blob.extend(struct.pack(f"<{len(key_offs)}I", *key_offs))
    index_blob.extend(struct.pack(f"<{len(data_offs)}I", *data_offs))
    index_blob.extend(keys_blob)

    index_offset = HEADER_LEN
    index_len = len(index_blob)
    blocks_offset = HEADER_LEN + ((index_len + 3) // 4) * 4
    blocks_len = len(blocks_blob)

    out = bytearray(HEADER_LEN)
    out[0:8] = MAGIC
    struct.pack_into(
        "<11I",
        out,
        8,
        3,
        top_n,
        max_rlen,
        len(items),
        total_entries,
        n_blocks,
        block_size,
        index_offset,
        index_len,
        blocks_offset,
        blocks_len,
    )
    out.extend(index_blob)
    while len(out) < blocks_offset:
        out.append(0)
    out.extend(blocks_blob)

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with open(dst_path, "wb") as f:
        f.write(out)

    return len(items), total_entries, n_blocks, len(out)


def verify_v3(path: str) -> None:
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == MAGIC, "bad magic"
    ver, _top_n, max_span, readings, entries, blocks, _bsize, idx_off, idx_len, blk_off, blk_len = (
        struct.unpack_from("<11I", data, 8)
    )
    assert ver == 3, f"expected v3, got v{ver}"
    assert idx_off + idx_len <= len(data)
    assert blk_off + blk_len <= len(data)
    key_offs = struct.unpack_from(f"<{blocks + 1}I", data, idx_off)
    data_offs = struct.unpack_from(f"<{blocks + 1}I", data, idx_off + 4 * (blocks + 1))
    keys_blob_at = idx_off + 8 * (blocks + 1)

    seen_readings = 0
    seen_entries = 0
    prev_first = b""
    for bi in range(blocks):
        fk = data[keys_blob_at + key_offs[bi] : keys_blob_at + key_offs[bi + 1]]
        if bi > 0:
            assert fk > prev_first, f"block {bi} first key out of order"
        prev_first = fk
        raw = zlib.decompress(data[blk_off + data_offs[bi] : blk_off + data_offs[bi + 1]], -15)
        p = 0
        prev_r = b""
        first_in_block = None
        while p < len(raw):
            lcp = raw[p]
            suf_len = raw[p + 1]
            p += 2
            cur_r = prev_r[:lcp] + raw[p : p + suf_len]
            p += suf_len
            cur_r.decode("utf-8")
            if first_in_block is None:
                first_in_block = cur_r
            else:
                assert cur_r > prev_r, f"reading order broken in block {bi}"
            prev_r = cur_r
            mc = raw[p]
            sc = raw[p + 1]
            p += 2
            for _ in range(mc + sc):
                slen = raw[p]
                p += 1
                raw[p : p + slen].decode("utf-8")
                p += slen + 2
                seen_entries += 1
            seen_readings += 1
        assert first_in_block == fk, f"block {bi} first key mismatch"
        assert p == len(raw), f"block {bi} trailing bytes"

    assert seen_readings == readings, f"readings mismatch: {seen_readings} != {readings}"
    assert seen_entries == entries, f"entries mismatch: {seen_entries} != {entries}"
    print(f"Verified MTSMDICT v3: max_span={max_span} readings={readings:,} entries={entries:,} blocks={blocks:,} size={len(data)/1024/1024:.2f} MiB")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert MTSMDICT v2 lexicon.dict into block-deflated v3 lexicon_lite.dict")
    ap.add_argument("--input", required=True, help="Path to full MTSMDICT v2 lexicon.dict")
    ap.add_argument("--output", required=True, help="Output path for lexicon_lite.dict")
    ap.add_argument("--verify", action="store_true", help="Decompress and verify every block after writing")
    args = ap.parse_args()

    readings, entries, blocks, nbytes = build_v3(args.input, args.output)
    print(f"Wrote {args.output}: readings={readings:,} entries={entries:,} blocks={blocks:,} size={nbytes:,} bytes ({nbytes/1024/1024:.2f} MiB)")
    if args.verify:
        verify_v3(args.output)


if __name__ == "__main__":
    main()
