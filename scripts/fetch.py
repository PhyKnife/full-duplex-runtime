#!/usr/bin/env python3
"""通用下载/解压工具（不依赖 curl/wget）：python3 scripts/fetch.py OUT URL [URL...] [--extract-to DIR]"""
from __future__ import annotations

import argparse
import os
import ssl
import sys
import tarfile
import urllib.request


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        return urllib.request.urlopen(req, timeout=180)
    except Exception as exc:  # 公开文件：SSL 校验失败时降级
        if "CERTIFICATE" in str(exc).upper() or isinstance(exc, ssl.SSLError):
            print("SSL 校验失败，降级为不校验证书: " + url, file=sys.stderr)
            return urllib.request.urlopen(req, timeout=180, context=ssl._create_unverified_context())
        raise


def download(urls: list[str], out: str) -> int:
    last = None
    for url in urls:
        try:
            print("downloading " + url)
            with _open(url) as r, open(out, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(out) > 0:
                return 0
            last = "empty file"
        except Exception as exc:
            last = exc
            print("failed: " + url + " -> " + str(exc), file=sys.stderr)
    print("all urls failed: " + str(last), file=sys.stderr)
    return 1


def extract_tar(path: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(path, "r:*") as tf:
        tf.extractall(dest)
    print("extracted " + path + " -> " + dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="下载/解压工具")
    ap.add_argument("out")
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--extract-to", default=None)
    args = ap.parse_args(argv)
    if not os.path.exists(args.out) or os.path.getsize(args.out) == 0:
        rc = download(args.urls, args.out)
        if rc:
            return rc
    if args.extract_to:
        extract_tar(args.out, args.extract_to)
    return 0


if __name__ == "__main__":
    sys.exit(main())
