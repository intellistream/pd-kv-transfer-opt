"""Stage the verified ARM64 CANN and Python files in an experiment directory."""

import hashlib
import os
import json
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath


REGISTRY = "https://swr.cn-south-1.myhuaweicloud.com/v2/ascendhub/cann/blobs/sha256:"
LAYERS = (
    ("ba284733d5f289b2722a450dbb872c03b9e4de91d45cac48654d796faee0e2a3", 181_526_803),
    ("5ce2f058f092e9bd6b371773ce68cafdb1acb577038dcbdf4798d8097661a687", 4_280_972_307),
)
PREFIXES = ("usr/local/python3.12.13", "usr/local/Ascend")
RESERVE = 15 * 2**30
EXTRACTION_BUDGET = 32 * 2**30


def require_space(path: Path, additional: int) -> None:
    available = shutil.disk_usage(path).free
    if available < RESERVE + additional:
        raise RuntimeError(f"Available disk space {available} B falls below the reserve plus {additional} B")


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while data := source.read(8 * 2**20):
            digest.update(data)
    return digest.hexdigest()


def open_blob(digest: str):
    request = urllib.request.Request(REGISTRY + digest)
    try:
        return urllib.request.urlopen(request, timeout=90)
    except urllib.error.HTTPError as error:
        challenge = error.headers.get("WWW-Authenticate", "")
        if error.code != 401 or not challenge.lower().startswith("bearer "):
            raise
        settings = dict(re.findall(r'(\w+)="([^"]+)"', challenge))
        realm = urllib.parse.urlsplit(settings.pop("realm", ""))
        if realm.scheme != "https" or not realm.hostname or not realm.hostname.endswith(".myhuaweicloud.com"):
            raise RuntimeError("Unknown authentication service for AscendHub") from error
        settings["scope"] = "repository:ascendhub/cann:pull"
        with urllib.request.urlopen(realm._replace(query=urllib.parse.urlencode(settings)).geturl(), timeout=20) as f:
            credentials = json.load(f)
        token = credentials.get("token") or credentials.get("access_token")
        if not token:
            raise RuntimeError("The AscendHub read token is unavailable") from error
        request.add_header("Authorization", "Bearer " + token)
        return urllib.request.urlopen(request, timeout=90)


def download_blob(directory: Path, digest: str, size: int) -> Path:
    destination = directory / (digest + ".tar.gz")
    if destination.exists():
        if destination.stat().st_size != size or digest_file(destination) != digest:
            raise ValueError(f"Previously staged blob {destination.name} failed verification")
        return destination
    require_space(directory, size)
    partial = directory / (digest + ".downloading")
    checksum = hashlib.sha256()
    with open_blob(digest) as response, partial.open("wb") as out:
        received = 0
        while data := response.read(8 * 2**20):
            received += len(data)
            if received > size:
                raise ValueError(f"Registry returned extra bytes for {digest}")
            require_space(directory, len(data))
            checksum.update(data)
            out.write(data)
    if received != size or checksum.hexdigest() != digest:
        raise ValueError(f"Registry blob {digest} failed size or digest verification")
    partial.replace(destination)
    print(f"verified_blob={digest} bytes={size}", flush=True)
    return destination


def selected(name: str) -> bool:
    return any(name == prefix or name.startswith(prefix + "/") for prefix in PREFIXES)


def extract_layer(source: Path, root: Path, budget: int) -> int:
    written = 0
    pending_links = []
    with tarfile.open(source, "r|gz") as archive:
        for member in archive:
            name = str(PurePosixPath(member.name))
            if not selected(name):
                continue
            if ".." in PurePosixPath(name).parts:
                raise ValueError(f"Unsafe image path {name}")
            destination = root / name
            if not destination.parent.resolve().is_relative_to(root):
                raise ValueError(f"Image member would write outside the experiment {name}")
            if destination.name.startswith(".wh."):
                raise ValueError(f"Selected image tree contains an unhandled layer whiteout {name}")
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            elif member.issym():
                link = member.linkname
                if link.startswith("/"):
                    if not selected(link.lstrip("/")):
                        raise ValueError(f"Selected image tree has external symlink {name} → {link}")
                    link = os.path.relpath(root / link.lstrip("/"), destination.parent)
                if not (destination.parent / link).resolve().is_relative_to(root):
                    raise ValueError(f"Image symlink would escape the experiment {name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not destination.is_symlink() or os.readlink(destination) != link:
                    destination.symlink_to(link)
            elif member.islnk():
                pending_links.append((destination, root / member.linkname.lstrip("./")))
            elif member.isfile():
                written += member.size
                if written > budget:
                    raise RuntimeError("Selected CANN image files exceed the staging estimate")
                require_space(root, member.size)
                if destination.is_symlink():
                    raise ValueError(f"Image layer would overwrite a symbolic link {name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream, destination.open("wb") as out:
                    shutil.copyfileobj(stream, out, 4 * 2**20)
                destination.chmod(member.mode & 0o755)
    for destination, link in pending_links:
        if not link.resolve().is_relative_to(root) or not link.is_file():
            raise ValueError(f"Hard link has no staged target {destination}")
        if destination.exists() and destination.samefile(link):
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(link, destination)
    return written


def main() -> None:
    directory = Path(sys.argv[1]).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    root = directory / "vendor"
    if (directory / "cann-image-ready").is_file():
        print(f"vendor_root={root} (previously verified)")
        return
    require_space(directory, EXTRACTION_BUDGET + sum(size for _, size in LAYERS))
    root.mkdir(exist_ok=True)
    left = EXTRACTION_BUDGET
    for digest, size in LAYERS:
        blob = download_blob(directory, digest, size)
        extracted = extract_layer(blob, root, left)
        left -= extracted
        print(f"extracted_blob={digest} selected_bytes={extracted}", flush=True)
    if not (root / "usr/local/python3.12.13/bin/python3.12").is_file():
        raise RuntimeError("The staged image does not contain Python 3.12")
    if not (root / "usr/local/Ascend/cann-9.1.0").is_dir():
        raise RuntimeError("The staged image does not contain CANN 9.1.0")
    (directory / "cann-image-ready").write_text("9.1.0-910b-ubuntu22.04-py3.12\n")
    print(f"vendor_root={root}", flush=True)


if __name__ == "__main__":
    main()
