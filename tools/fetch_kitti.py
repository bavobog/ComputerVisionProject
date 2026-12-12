#!/usr/bin/env python3
"""Fetch single KITTI odometry files out of the official zips with HTTP range requests.

The velodyne zip is 85 GB; this downloads its 5 MB listing plus only the frames asked for.
Stdlib only, so it runs on any python3 without a virtualenv.
"""

import argparse
import http.client
import io
import os
import struct
import sys
import zipfile
import zlib

HOST = "s3.eu-central-1.amazonaws.com"
PREFIX = "/avg-kitti/"
VELODYNE_ZIP = "data_odometry_velodyne.zip"
POSES_ZIP = "data_odometry_poses.zip"
CALIB_ZIP = "data_odometry_calib.zip"
SEQUENCES_WITH_POSES = range(0, 11)

LOCAL_HEADER = struct.Struct("<4s5H3L2H")
LOCAL_EXTRA_SLACK = 256


class Remote:
    """One keep-alive HTTPS connection that serves byte ranges and counts what it downloads."""

    def __init__(self):
        self.conn = http.client.HTTPSConnection(HOST, timeout=60)
        self.downloaded = 0

    def size(self, name):
        self.conn.request("HEAD", PREFIX + name)
        resp = self.conn.getresponse()
        resp.read()
        if resp.status != 200:
            sys.exit(f"HEAD {name}: HTTP {resp.status}")
        return int(resp.getheader("Content-Length"))

    def get(self, name, start, end):
        """Bytes [start, end) of the named object."""
        self.conn.request("GET", PREFIX + name, headers={"Range": f"bytes={start}-{end - 1}"})
        resp = self.conn.getresponse()
        data = resp.read()
        if resp.status != 206:
            sys.exit(f"GET {name} [{start}, {end}): HTTP {resp.status}")
        self.downloaded += len(data)
        return data


class RemoteFile(io.RawIOBase):
    """Seekable read-only view of a remote object, enough for zipfile to read the listing."""

    def __init__(self, remote, name):
        self.remote, self.name, self.pos = remote, name, 0
        self.length = remote.size(name)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.length}[whence] + offset
        return self.pos

    def readinto(self, buf):
        end = min(self.length, self.pos + len(buf))
        if end <= self.pos:
            return 0
        data = self.remote.get(self.name, self.pos, end)
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def list_zip(remote, name):
    raw = io.BufferedReader(RemoteFile(remote, name), buffer_size=1 << 16)
    return {info.filename: info for info in zipfile.ZipFile(raw).infolist()}


def read_entry(remote, zip_name, info):
    """Download one member in a single range request, decompress it, and check its CRC."""
    name_len = len(info.orig_filename.encode())
    start = info.header_offset
    end = start + LOCAL_HEADER.size + name_len + LOCAL_EXTRA_SLACK + info.compress_size
    buf = remote.get(zip_name, start, end)
    sig, *_, n, e = LOCAL_HEADER.unpack_from(buf)
    if sig != b"PK\x03\x04":
        sys.exit(f"{zip_name}:{info.filename}: bad local header")
    data_start = LOCAL_HEADER.size + n + e
    if data_start + info.compress_size > len(buf):
        buf += remote.get(zip_name, start + len(buf), start + data_start + info.compress_size)
    data = buf[data_start : data_start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -zlib.MAX_WBITS)
    elif info.compress_type != zipfile.ZIP_STORED:
        sys.exit(f"{zip_name}:{info.filename}: unsupported compression {info.compress_type}")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        sys.exit(f"{zip_name}:{info.filename}: size or CRC mismatch")
    return data


def write_atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def parse_frames(spec):
    lo, _, hi = spec.partition(":")
    return int(lo) if lo else 0, int(hi) if hi else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="cache directory, e.g. ~/.cache/imls-slam/kitti")
    ap.add_argument("--seq", type=int, required=True, help="odometry sequence, 0 to 21")
    ap.add_argument("--frames", default=":", help="python-style slice, e.g. 0:50 (default: all)")
    args = ap.parse_args()

    seq = f"{args.seq:02d}"
    out = os.path.join(os.path.expanduser(args.root), seq)
    lo, hi = parse_frames(args.frames)

    # name inside the zip -> local path; existing files are complete because writes are atomic
    small = {
        CALIB_ZIP: {
            f"dataset/sequences/{seq}/calib.txt": os.path.join(out, "calib.txt"),
            f"dataset/sequences/{seq}/times.txt": os.path.join(out, "times.txt"),
        },
    }
    if args.seq in SEQUENCES_WITH_POSES:
        small[POSES_ZIP] = {f"dataset/poses/{seq}.txt": os.path.join(out, "poses.txt")}

    frame_path = lambda i: os.path.join(out, "velodyne", f"{i:06d}.bin")
    if hi is not None and all(os.path.exists(frame_path(i)) for i in range(lo, hi)) and all(
        os.path.exists(p) for files in small.values() for p in files.values()
    ):
        print(f"{out}: frames {lo}:{hi} already present, nothing to download")
        return

    remote = Remote()
    for zip_name, files in small.items():
        missing = {k: p for k, p in files.items() if not os.path.exists(p)}
        if missing:
            listing = list_zip(remote, zip_name)
            for key, path in missing.items():
                write_atomic(path, read_entry(remote, zip_name, listing[key]))

    listing = list_zip(remote, VELODYNE_ZIP)
    prefix = f"dataset/sequences/{seq}/velodyne/"
    frames = sorted(k for k in listing if k.startswith(prefix) and k.endswith(".bin"))[lo:hi]
    if not frames:
        sys.exit(f"sequence {seq} has no frames in {args.frames}")
    fetched = 0
    for key in frames:
        path = os.path.join(out, "velodyne", os.path.basename(key))
        if not os.path.exists(path):
            write_atomic(path, read_entry(remote, VELODYNE_ZIP, listing[key]))
            fetched += 1
            print(f"\r{fetched} frames fetched, {remote.downloaded / 1e6:.1f} MB", end="", flush=True)
    print(f"\n{out}: {len(frames)} frames present, downloaded {remote.downloaded / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
