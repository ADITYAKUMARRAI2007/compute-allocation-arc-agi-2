"""Make Merlin's vLLM extension load on glibc 2.35 (Kaggle's pinned image).

The Merlin 3.0.0 wheel was built on glibc >= 2.38. Its only newer-glibc references are
``__isoc23_strtol`` and ``__isoc23_strtoll`` (GLIBC_2.38): the C23 variants that GCC 13+
emits for ``strtol``/``strtoll`` and that differ only in accepting a ``0b`` prefix. This
rebinds each one in place to the plain symbol at GLIBC_2.2.5 (its name is the suffix of
the C23 name in .dynstr, so no string changes) and marks the then-unused GLIBC_2.38
requirement weak. Anything else that needs a newer glibc is refused, not patched.
Standard library only.
"""
import hashlib
import re
import struct
from pathlib import Path

SHT_DYNSYM, SHT_GNU_VERNEED, SHT_GNU_VERSYM = 11, 0x6ffffffe, 0x6fffffff
VER_FLG_WEAK = 0x2
C23_PREFIX = '__isoc23_'
REBIND = {'__isoc23_strtol', '__isoc23_strtoll', '__isoc23_strtoul', '__isoc23_strtoull'}


def _cstr(data, offset):
    return data[offset:data.index(b'\0', offset)].decode()


def _version(name):
    match = re.fullmatch(r'GLIBC_(\d+)\.(\d+)(?:\.(\d+))?', name)
    return tuple(int(x or 0) for x in match.groups()) if match else None


def _newer(version, host):
    parsed = _version(version)
    return bool(parsed) and parsed > tuple(host)+(0,)*(3-len(host))


def _sections(data):
    if data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
        raise ValueError('not a little-endian ELF64 file')
    shoff, = struct.unpack_from('<Q', data, 0x28)
    shentsize, shnum = struct.unpack_from('<HH', data, 0x3a)
    out = []
    for i in range(shnum):
        _, kind, _, _, offset, size, link, _, _, entsize = struct.unpack_from('<IIQQQQIIQQ', data, shoff+i*shentsize)
        out.append({'type': kind, 'offset': offset, 'size': size, 'link': link, 'entsize': entsize})
    return out


def _verneed(data, section, strtab):
    """[(library, version name, vna_other, offset of vna_flags)]."""
    entries, pos = [], section['offset']
    while True:
        _, cnt, file_off, aux, nxt = struct.unpack_from('<HHIII', data, pos)
        library = _cstr(data, strtab+file_off)
        apos = pos+aux
        for _ in range(cnt):
            _, flags, other, name, anext = struct.unpack_from('<IHHII', data, apos)
            entries.append((library, _cstr(data, strtab+name), other, apos+4))
            apos += anext
        if not nxt:
            return entries
        pos += nxt


def glibc_needs(path, host=(2, 35)):
    """Symbols that require a glibc version newer than ``host`` (strong references only)."""
    data = Path(path).read_bytes()
    return _scan(data, host)[0]


def _scan(data, host):
    sections = _sections(data)
    dynsym = next(s for s in sections if s['type'] == SHT_DYNSYM)
    versym = next((s for s in sections if s['type'] == SHT_GNU_VERSYM), None)
    verneed = next((s for s in sections if s['type'] == SHT_GNU_VERNEED), None)
    if versym is None or verneed is None:
        return [], None
    strtab = sections[dynsym['link']]['offset']
    needs = _verneed(data, verneed, sections[verneed['link']]['offset'])
    by_index = {other: (lib, name, flag_at) for lib, name, other, flag_at in needs}
    too_new = []
    for i in range(dynsym['size']//dynsym['entsize']):
        sym_at = dynsym['offset']+i*dynsym['entsize']
        name_off, = struct.unpack_from('<I', data, sym_at)
        ver_at = versym['offset']+2*i
        index, = struct.unpack_from('<H', data, ver_at)
        lib, version, _ = by_index.get(index & 0x7fff, (None, '', 0))
        if lib == 'libc.so.6' and _newer(version, host):
            too_new.append({'symbol': _cstr(data, strtab+name_off), 'version': version, 'sym_at': sym_at,
                            'ver_at': ver_at, 'name_off': name_off, 'strtab': strtab})
    return too_new, (needs, by_index)


def patch_file(path, host=(2, 35)):
    """Patch ``path`` in place; returns the rebound symbols ([] when nothing needed patching)."""
    path = Path(path)
    data = bytearray(path.read_bytes())
    too_new, tables = _scan(data, host)
    if not too_new:
        return []
    needs, _ = tables
    unknown = sorted({t['symbol'] for t in too_new} - REBIND)
    if unknown:
        raise RuntimeError(f'{path.name} needs newer-glibc symbols that cannot be rebound: {unknown}')
    base = [other for lib, name, other, _ in needs if lib == 'libc.so.6' and name == 'GLIBC_2.2.5']
    if not base:
        raise RuntimeError(f'{path.name} has no libc GLIBC_2.2.5 version entry to rebind to')
    for t in too_new:
        plain = t['symbol'][len(C23_PREFIX):]
        if _cstr(data, t['strtab']+t['name_off']+len(C23_PREFIX)) != plain:
            raise RuntimeError(f'unexpected .dynstr layout for {t["symbol"]}')
        struct.pack_into('<I', data, t['sym_at'], t['name_off']+len(C23_PREFIX))
        struct.pack_into('<H', data, t['ver_at'], base[0])
    left, _ = _scan(data, host)
    if left:
        raise RuntimeError(f'{path.name}: still needs {left}')
    # No symbol uses the newer version entries now; weak entries are not checked by the loader.
    for lib, name, _, flag_at in needs:
        if lib == 'libc.so.6' and _newer(name, host):
            flags, = struct.unpack_from('<H', data, flag_at)
            struct.pack_into('<H', data, flag_at, flags | VER_FLG_WEAK)
    tmp = path.with_name(path.name+'.glibc_tmp')
    tmp.write_bytes(bytes(data))
    tmp.chmod(path.stat().st_mode)
    tmp.replace(path)
    return sorted({t['symbol'] for t in too_new})


def patch_merlin_tree(tree, host=(2, 35)):
    """Patch every newer-glibc build product of a Merlin checkout and refresh its recorded hashes."""
    tree = Path(tree)
    sums = tree/'.build-products.sha256'
    lines = [line for line in sums.read_text().splitlines() if line.strip()]
    report, out = {}, []
    for line in lines:
        digest, rel = re.fullmatch(r'([0-9a-fA-F]{64}) [ *](.+)', line).groups()
        target = tree/rel
        if '.so' in target.name and target.read_bytes()[:4] == b'\x7fELF':
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest.lower():
                raise RuntimeError(f'{rel} does not match its recorded hash before patching')
            patched = patch_file(target, host)
            if patched:
                report[rel] = patched
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
        out.append(f'{digest}  {rel}')
    if report:
        sums.write_text('\n'.join(out)+'\n')
    return report


def host_glibc():
    import os
    version = os.confstr('CS_GNU_LIBC_VERSION').split()[-1]
    return tuple(int(x) for x in version.split('.'))


def patch_installation(root, host=None):
    """The checkout's recorded build products, then any other vLLM extension under ``root`` (e.g. the venv)."""
    host = host or host_glibc()
    report = patch_merlin_tree(root, host)
    for path in sorted(Path(root).glob('**/vllm/*.so')):
        rel = str(path.relative_to(root))
        if rel not in report:
            patched = patch_file(path, host)
            if patched:
                report[rel] = patched
    return report


def remaining_needs(root, host=None):
    """Report-only scan: every ELF library under ``root`` that still needs a newer glibc."""
    host = host or host_glibc()
    out = {}
    for path in Path(root).rglob('*.so*'):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            with open(path, 'rb') as f:
                if f.read(4) != b'\x7fELF':
                    continue
            needs = glibc_needs(path, host)
        except (OSError, ValueError, StopIteration, struct.error):
            continue
        if needs:
            out[str(path.relative_to(root))] = sorted({f"{n['symbol']}@{n['version']}" for n in needs})
    return out


if __name__ == '__main__':
    import json
    import sys
    patched = patch_installation(sys.argv[1])
    print(json.dumps({'host_glibc': host_glibc(), 'patched': patched, 'still_newer': remaining_needs(sys.argv[1])}))
