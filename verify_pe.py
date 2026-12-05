import struct, sys, hashlib

def align_up(v, a): return (v + a - 1) & ~(a - 1)

def main(path):
    d = open(path, "rb").read()
    fsz = len(d)
    bad = []
    pe = struct.unpack_from("<I", d, 0x3C)[0]
    assert d[pe:pe+4] == b"PE\0\0", "no PE signature"
    nsec, = struct.unpack_from("<H", d, pe + 6)
    opt_size, = struct.unpack_from("<H", d, pe + 20)
    opt = pe + 24
    magic, = struct.unpack_from("<H", d, opt)
    sec_align, file_align = struct.unpack_from("<II", d, opt + 32)
    size_of_image, size_of_headers = struct.unpack_from("<II", d, opt + 56)
    checksum, = struct.unpack_from("<I", d, opt + 64)
    num_dirs, = struct.unpack_from("<I", d, opt + 108)
    tbl = opt + opt_size
    print(f"file={fsz:#x} sections={nsec} magic={magic:#x} secAlign={sec_align:#x} fileAlign={file_align:#x}")
    print(f"SizeOfImage={size_of_image:#x} SizeOfHeaders={size_of_headers:#x} checksum={checksum:#x}")
    if tbl + nsec * 40 > size_of_headers: bad.append("section table exceeds SizeOfHeaders")
    if nsec > 96: bad.append("more than 96 sections")
    if num_dirs > 4:
        cert_rva, cert_sz = struct.unpack_from("<II", d, opt + 112 + 32)
        if cert_rva or cert_sz: bad.append("certificate directory not cleared")
    prev_end_va, prev_end_raw = 0, size_of_headers
    secs = []
    for i in range(nsec):
        o = tbl + i * 40
        name = d[o:o+8].split(b"\0")[0].decode("ascii", "replace")
        vs, va, rs, rp = struct.unpack_from("<IIII", d, o + 8)
        ch, = struct.unpack_from("<I", d, o + 36)
        secs.append((name, vs, va, rs, rp, ch))
        print(f"{name:<9} va={va:#010x} vs={vs:#010x} raw={rp:#010x} rs={rs:#010x} ch={ch:#010x}")
        if va % sec_align: bad.append(f"{name}: VA not section-aligned")
        if va < prev_end_va: bad.append(f"{name}: VA overlaps/out of order (prev end {prev_end_va:#x})")
        if rs:
            if rp % file_align: bad.append(f"{name}: raw ptr not file-aligned")
            if rs % file_align: bad.append(f"{name}: raw size not file-aligned")
            if rp + rs > fsz: bad.append(f"{name}: raw data past EOF ({rp+rs:#x} > {fsz:#x})")
            if rp < prev_end_raw and i: bad.append(f"{name}: raw data overlaps previous")
            prev_end_raw = rp + rs
        prev_end_va = va + align_up(max(vs, 1), sec_align)
    last = secs[-1]
    want = align_up(last[2] + max(last[1], 1), sec_align)
    if size_of_image != want: bad.append(f"SizeOfImage {size_of_image:#x} != expected {want:#x}")
    print("sha256:", hashlib.sha256(d).hexdigest())
    print("\nPROBLEMS:" if bad else "\nPE structure looks consistent.")
    for b in bad: print(" -", b)

main(sys.argv[1])