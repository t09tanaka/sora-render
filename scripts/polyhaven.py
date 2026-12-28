#!/usr/bin/env python3
"""Search and fetch the CC0 HDRIs, textures and models of https://polyhaven.com for sora-render.

    polyhaven.py search <words> --type hdris|models|textures [--limit 10]
    polyhaven.py fetch <asset_id> [--res 1k|2k|4k] --out <directory>

`fetch` prints JSON to paste into a scene file that lies in --out. The API needs no key; its terms are at
https://polyhaven.com/our-api.
"""

import argparse
import hashlib
import http.client
import json
import os
import posixpath
import re
import ssl
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.polyhaven.com"
USER_AGENT = "sora-render-polyhaven/0.8"
HOSTS = ("polyhaven.org", "polyhaven.com")
ASSET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
PATH_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,127}")
TYPES = ("hdris", "models", "textures")
MAX_JSON = 32 << 20
MAX_FILE = 2 << 30


class Failure(Exception):
    pass


def check_url(url):
    parts = urllib.parse.urlsplit(url) if isinstance(url, str) else None
    host = (parts.hostname or "") if parts else ""
    if not parts or parts.scheme != "https" or not any(host == h or host.endswith("." + h) for h in HOSTS):
        raise Failure(f"not an https URL of Poly Haven: {url!r}")


class CheckedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def tls_context():
    context = ssl.create_default_context()
    paths = ssl.get_default_verify_paths()
    # Some Python installations come without certificates; the system has them.
    if not paths.cafile and not context.cert_store_stats()["x509_ca"] and os.path.isfile("/etc/ssl/cert.pem"):
        context.load_verify_locations("/etc/ssl/cert.pem")
    return context


def open_url(url):
    check_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(CheckedRedirects, urllib.request.HTTPSHandler(context=tls_context()))
    return opener.open(request, timeout=60)


def get_json(path):
    with open_url(API + path) as response:
        body = response.read(MAX_JSON + 1)
    if len(body) > MAX_JSON:
        raise Failure("the answer of the API is too large")
    data = json.loads(body)
    if not isinstance(data, dict):
        raise Failure("unexpected answer of the API")
    return data


def search(query, kind, limit):
    words = query.lower().split()
    found = []
    for asset, info in get_json(f"/assets?t={kind}").items():
        labels = [asset, str(info.get("name", ""))] + list(info.get("tags", [])) + list(info.get("categories", []))
        text = " ".join(map(str, labels)).lower()
        if all(word in text for word in words):
            found.append((-info.get("download_count", 0), asset, info))
    return [{"id": asset, "name": info.get("name", asset), "max_resolution": info.get("max_resolution")}
            for _, asset, info in sorted(found, key=lambda item: item[:2])[:limit]]


def safe_parts(relative):
    """The components of a relative path from the API, none of which can leave a directory."""
    parts = relative.split("/") if isinstance(relative, str) else [""]
    # A full match of PATH_PART rules out "", ".", "..", backslashes, drive letters and control characters.
    if not all(PATH_PART.fullmatch(part) for part in parts):
        raise Failure(f"unsafe file name from the API: {relative!r}")
    return parts


def url_name(url):
    check_url(url)
    name = posixpath.basename(urllib.parse.urlsplit(url).path)
    safe_parts(name)
    return name


def entry(files, map_name, res, formats):
    """The first of the formats that there is of this map, or None."""
    at_res = files.get(map_name, {}).get(res, {}) if map_name else {}
    for extension in formats:
        if extension in at_res:
            return at_res[extension]
    return None


def no_resolution(files, map_name, res):
    offered = ", ".join(files.get(map_name, {})) or "nothing"
    return Failure(f"no usable {map_name or 'map'} at {res}; there is: {offered}")


def plan_hdri(asset, files, res):
    info = entry(files, "hdri", res, ("hdr",))
    if not info:
        raise no_resolution(files, "hdri", res)
    path = f"{asset}/{url_name(info['url'])}"
    return [(path, info)], {"environment_map": {"image": path}}


def plan_model(asset, files, res):
    info = entry(files, "gltf", res, ("gltf",))
    if not info:
        raise no_resolution(files, "gltf", res)
    path = f"{asset}/{url_name(info['url'])}"
    downloads = [(path, info)]
    for relative, dependency in info.get("include", {}).items():
        downloads.append(("/".join([asset, *safe_parts(relative)]), dependency))
    return downloads, {"gltf": path}


def plan_texture(asset, files, res):
    by_name = {name.lower(): name for name in files}
    colour = next((by_name[n] for n in ("diffuse", "diff", "col_1", "col1", "color") if n in by_name), None)
    colour = colour or next((by_name[n] for n in sorted(by_name) if n.startswith("col")), None)
    downloads, textures, material = [], {}, {"base_color": 1}

    def add(map_name, short, linear):
        info = entry(files, map_name, res, ("jpg", "png"))
        if not info:
            return None
        path = f"{asset}/{url_name(info['url'])}"
        downloads.append((path, info))
        name = f"{asset}_{short}"
        textures[name] = {"image": path, "color_space": "linear"} if linear else {"image": path}
        return name

    name = add(colour, "diff", False)
    if not name:
        raise no_resolution(files, colour, res)
    material["base_color_tex"] = name
    name = add(by_name.get("nor_gl"), "nor_gl", True)  # green up; nor_dx is not
    if name:
        material["normal_texture"] = name
    # Textures multiply the values, so these have to be 1.
    name = add(by_name.get("arm"), "arm", True)  # occlusion, roughness (green), metallic (blue)
    if name:
        material.update(roughness=1, roughness_tex=name, metallic=1, metallic_tex=name)
    else:
        for key, short, map_name in (("roughness", "rough", by_name.get("rough")),
                                     ("metallic", "metal", by_name.get("metal"))):
            name = add(map_name, short, True)
            if name:
                material.update({key: 1, key + "_tex": name})
    return downloads, {"textures": textures, "materials": {asset: material}}


def destination(root, relative):
    """Where `relative` goes below `root`, making directories but following no symbolic link."""
    parts = safe_parts(relative)
    path = root
    for part in parts[:-1]:
        path = path / part
        if path.is_symlink():
            raise Failure(f"will not write through a symbolic link: {path}")
        path.mkdir(exist_ok=True)
    path = path / parts[-1]
    if path.is_symlink():
        raise Failure(f"will not write over a symbolic link: {path}")
    return path


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(info, target):
    """True if `target` was downloaded, False if it is there already."""
    size, md5 = info.get("size"), info.get("md5")
    if not isinstance(size, int) or not 0 <= size <= MAX_FILE or not isinstance(md5, str):
        raise Failure(f"the API gives no usable size and md5 for {target.name}")
    if target.is_file() and target.stat().st_size == size and md5_of(target) == md5:
        return False
    digest, received = hashlib.md5(), 0
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".part-")
    try:
        with os.fdopen(handle, "wb") as out, open_url(info["url"]) as response:
            for block in iter(lambda: response.read(1 << 20), b""):
                received += len(block)
                if received > size:
                    break
                digest.update(block)
                out.write(block)
        if received != size or digest.hexdigest() != md5:
            raise Failure(f"download does not match its size and md5: {info['url']}")
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return True


def fetch(asset, res, out):
    """Downloads an asset below `out` and returns the JSON for a scene file there."""
    if not ASSET_ID.fullmatch(asset):
        raise Failure(f"not an asset id: {asset!r}")
    files = get_json(f"/files/{asset}")
    if "hdri" in files:
        plan = plan_hdri
    elif "gltf" in files:
        # Textures come with a glTF file as well, so the list of models decides.
        plan = plan_model if asset in get_json("/assets?t=models") else plan_texture
    else:
        plan = plan_texture
    try:
        downloads, snippet = plan(asset, files, res)
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        out = out.resolve()
        for _, info in downloads:
            check_url(info["url"])
        targets = [(destination(out, relative), info) for relative, info in downloads]
        for target, info in targets:
            fresh = download(info, target)
            print(f"{'fetched' if fresh else 'cached'}: {target}", file=sys.stderr)
    except (KeyError, TypeError, AttributeError) as error:
        raise Failure(f"unexpected answer of the API: {error!r}") from None
    return snippet


def main(argv=None):
    parser = argparse.ArgumentParser(description="CC0 assets of Poly Haven for sora-render.")
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("search", help="list assets that match all words")
    find.add_argument("query")
    find.add_argument("--type", choices=TYPES, required=True)
    find.add_argument("--limit", type=int, default=10)
    get = commands.add_parser("fetch", help="download an asset and print JSON for a scene file")
    get.add_argument("asset_id")
    get.add_argument("--res", choices=("1k", "2k", "4k"), default="1k")
    get.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "search" and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.command == "fetch" and not ASSET_ID.fullmatch(args.asset_id):
        parser.error(f"not an asset id: {args.asset_id!r}")
    try:
        if args.command == "search":
            print(json.dumps({"results": search(args.query, args.type, args.limit)}))
        else:
            print(json.dumps(fetch(args.asset_id, args.res, args.out), indent=2))
            print(f"paths are relative to {args.out}; put the scene file there", file=sys.stderr)
    except (Failure, OSError, ValueError, http.client.HTTPException) as error:
        print(f"polyhaven: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
