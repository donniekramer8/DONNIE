"""Copy the channel names and colours of a template OME-TIFF into DONNIE OME-TIFFs, in place.

Only the OME-XML (the ImageDescription tag of the first page) changes: the template's <Channel>
elements replace any in the file, everything else in the XML (size, pixel size) is kept. No pixel
data is read or rewritten, so each file takes well under a second however large it is.

How a file is changed, in an order that is safe to interrupt:
  1. the new XML is appended at the end of the file and flushed to disk;
  2. the tag's count and offset are pointed at it (16 bytes of the first IFD in a BigTIFF).
The old XML is left in place, unreferenced. Until step 2 the file still reads with its old
metadata; after it, with the new. The file is then re-opened and checked (XML, image shape,
pyramid levels, and the location of every image tile unchanged); if any check fails, the old
pointer is written back. Every file's original XML is saved to ome_channels_backup.json in its
folder, and --restore puts it back.

Usage (main environment):
    python set_ome_channels.py <file or folder> [...] [--template T.ome.tiff] [--dry-run]
    python set_ome_channels.py <folder> --restore
"""

import argparse
import json
import os
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import tifffile

TEMPLATE = Path('<TCGA_ROOT>/donnie_predictions/'
                'TCGA-3N-A9WC-01Z-00-DX1.C833FCAB-6329-4F90-88E5-CFDA0948047B.ome.tiff')
BACKUP_NAME = 'ome_channels_backup.json'
NS = {'ome': 'http://www.openmicroscopy.org/Schemas/OME/2016-06'}
CHANNEL_RE = re.compile(rb'<Channel\b[^>]*?/>|<Channel\b.*?</Channel>', re.S)
DESCRIPTION = 270


def read_description(path):
    """(raw XML bytes, tag info) for the ImageDescription of page 0, read straight from the file."""
    with tifffile.TiffFile(path) as tf:
        tag = tf.pages[0].tags.get(DESCRIPTION)
        if tag is None or tag.dtype != 2:
            raise ValueError('no ASCII ImageDescription on page 0')
        fmt = tf.tiff
        info = dict(entry=tag.offset, valueoffset=tag.valueoffset, count=tag.count,
                    tagformat2=fmt.tagformat2, offsetformat=fmt.offsetformat,
                    inline=tag.valueoffset == tag.offset + 4 + struct.calcsize(fmt.tagformat2[:2]))
        fh = tf.filehandle
        fh.seek(tag.valueoffset)
        raw = fh.read(tag.count)
    return raw.rstrip(b'\x00'), info


def fingerprint(path):
    """Everything about the image that must not change: series, levels, and where every tile lives."""
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        pages = []
        for lvl in s.levels:
            for p in lvl.pages:
                pages.append((p.shape, str(p.dtype), int(p.compression), p.dataoffsets, p.databytecounts))
        return dict(shape=s.shape, dtype=str(s.dtype), axes=s.axes,
                    levels=[lv.shape for lv in s.levels], pages=pages)


def channels(xml):
    """[(Name, Color)] of the Channel elements in an OME-XML string."""
    root = ET.fromstring(xml)
    return [(c.get('Name'), c.get('Color')) for c in root.iterfind('.//ome:Channel', NS)]


def without_channels(xml):
    root = ET.fromstring(xml)
    for px in root.iterfind('.//ome:Pixels', NS):
        for c in px.findall('ome:Channel', NS):
            px.remove(c)
    return ET.tostring(root)


def template_channels(template):
    """The template's <Channel>...</Channel> elements as raw bytes, exactly as written there."""
    xml, _ = read_description(template)
    block = b''.join(CHANNEL_RE.findall(xml))
    if not block:
        raise ValueError(f'{template} has no <Channel> elements')
    return block, channels(xml)


def with_channels(xml, block, want):
    """xml with its Channel elements replaced by block, checked to differ only in those elements."""
    root = ET.fromstring(xml)
    pixels = root.findall('.//ome:Pixels', NS)
    if len(pixels) != 1:
        raise ValueError(f'expected one <Pixels>, found {len(pixels)}')
    size_c = int(pixels[0].get('SizeC'))
    if size_c != len(want):
        raise ValueError(f'SizeC={size_c} but the template has {len(want)} channels')
    stripped = CHANNEL_RE.sub(b'', xml)
    if stripped.count(b'</Pixels>') != 1:
        raise ValueError('expected exactly one </Pixels>')
    new = stripped.replace(b'</Pixels>', block + b'</Pixels>')
    if channels(new) != want:
        raise ValueError('channels in the new XML do not match the template')
    if without_channels(new) != without_channels(xml):
        raise ValueError('the new XML differs from the old outside the Channel elements')
    return new


def point_description(path, info, valueoffset, count):
    """Rewrite the description tag's count and value offset (the only in-place change)."""
    entry = struct.pack(info['tagformat2'], count, struct.pack(info['offsetformat'], valueoffset))
    with open(path, 'r+b') as fh:
        fh.seek(info['entry'] + 4)
        fh.write(entry)
        fh.flush()
        os.fsync(fh.fileno())


def write_description(path, new, info):
    """Append new XML at the end of the file, then point the tag at it. Returns the new offset."""
    value = new + b'\x00'
    with open(path, 'r+b') as fh:
        end = fh.seek(0, os.SEEK_END)
        if end % 2:                       # values start on a word boundary
            fh.write(b'\x00')
            end += 1
        fh.write(value)
        fh.flush()
        os.fsync(fh.fileno())
    point_description(path, info, end, len(value))
    return end


def update(path, block, want, backup, dry_run):
    old, info = read_description(path)
    if info['inline']:
        raise ValueError('ImageDescription is stored inline; not an OME-TIFF written by DONNIE')
    new = with_channels(old, block, want)
    if new == old:
        return 'already up to date'
    if dry_run:
        return f'would add {len(want)} channels ({len(old)} -> {len(new)} bytes of XML)'

    before = fingerprint(path)
    size = os.path.getsize(path)
    backup.setdefault(path.name, old.decode('utf-8'))
    save_backup(path.parent, backup)
    offset = write_description(path, new, info)
    try:
        got, _ = read_description(path)
        if got != new:
            raise RuntimeError('description read back does not match what was written')
        if fingerprint(path) != before:
            raise RuntimeError('image layout changed')
        with tifffile.TiffFile(path) as tf:
            if not tf.is_ome or [c for c, _ in channels(tf.pages[0].description)] != [n for n, _ in want]:
                raise RuntimeError('tifffile does not read the new channel names')
    except Exception:
        point_description(path, info, info['valueoffset'], info['count'])   # back to the old XML
        raise
    return f'added {len(want)} channels (XML at byte {offset:,}, file grew {os.path.getsize(path) - size:,} bytes)'


def restore(path, backup, dry_run):
    if path.name not in backup:
        return 'no backup, left as is'
    old = backup[path.name].encode('utf-8')
    cur, info = read_description(path)
    if cur == old:
        return 'already original'
    if dry_run:
        return 'would restore the original XML'
    before = fingerprint(path)
    write_description(path, old, info)
    if read_description(path)[0] != old or fingerprint(path) != before:
        point_description(path, info, info['valueoffset'], info['count'])
        raise RuntimeError('restore did not read back correctly; left as it was')
    return 'restored the original XML'


def load_backup(folder):
    f = folder / BACKUP_NAME
    return json.loads(f.read_text()) if f.exists() else {}


def save_backup(folder, backup):
    f = folder / BACKUP_NAME
    tmp = f.with_name(f.name + '.partial')
    tmp.write_text(json.dumps(backup, indent=1))
    os.replace(tmp, f)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('paths', nargs='+', type=Path, help='.ome.tiff files and/or folders of them')
    parser.add_argument('--template', type=Path, default=TEMPLATE, help='OME-TIFF whose channels to copy')
    parser.add_argument('--dry-run', action='store_true', help='check every file and report, change nothing')
    parser.add_argument('--restore', action='store_true', help=f'put back the original XML saved in {BACKUP_NAME}')
    args = parser.parse_args()

    files = []
    for p in args.paths:
        files += sorted(p.glob('*.ome.tiff')) if p.is_dir() else [p]
    template = args.template.resolve()
    if not args.restore:
        block, want = template_channels(template)
        print(f'template: {template.name}: ' + ', '.join(n for n, _ in want))

    backups, n_bad = {}, 0
    for k, path in enumerate(files, 1):
        if path.resolve() == template and not args.restore:
            print(f'[{k}/{len(files)}] {path.name}: the template itself, skipping')
            continue
        backup = backups.setdefault(path.parent, load_backup(path.parent))
        try:
            msg = (restore(path, backup, args.dry_run) if args.restore
                   else update(path, block, want, backup, args.dry_run))
        except Exception as exc:
            n_bad += 1
            msg = f'FAILED, left unchanged: {exc}'
        print(f'[{k}/{len(files)}] {path.name}: {msg}', flush=True)
    print(f'done: {len(files) - n_bad}/{len(files)} ok' + (' (dry run, nothing changed)' if args.dry_run else ''))


if __name__ == '__main__':
    main()
