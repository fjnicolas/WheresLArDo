"""Getting the data file onto the machine the notebook is running on.

The sample file is hosted somewhere public; set DEMO_URL below to point at
it. If no URL is configured, a demo file is generated locally instead, so
the notebooks always have something to show.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import urllib.parse
import urllib.request

# ---------------------------------------------------------------------------
# EDIT THIS once the sample file is hosted. See README for where to put it.
# A Zenodo or CERNBox direct link works as-is; for Google Drive, paste the
# sharing link and it will be converted to a direct download automatically.
DEMO_URL = ""
# ---------------------------------------------------------------------------

CACHE_DIR = os.environ.get("LARCOLAB_CACHE", "lar_data")


def _gdrive_direct(url: str) -> str:
    """Turn a Google Drive sharing link into a direct-download link."""
    if "drive.google.com" not in url:
        return url
    file_id = None
    if "/file/d/" in url:
        file_id = url.split("/file/d/")[1].split("/")[0]
    else:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "id" in q:
            file_id = q["id"][0]
    if not file_id:
        return url
    return f"https://drive.google.com/uc?export=download&id={file_id}"


def _human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def fetch(url: str, dest: str | None = None, force: bool = False) -> str:
    """Download `url` into the cache directory and return the local path.

    If the file is already there, it is not downloaded again.
    """
    url = _gdrive_direct(url)
    if dest is None:
        name = os.path.basename(urllib.parse.urlparse(url).path) or "data.root"
        if not name.endswith(".root"):
            name = "data.root"
        dest = os.path.join(CACHE_DIR, name)

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.exists(dest) and not force:
        print(f"Already downloaded: {dest} ({_human(os.path.getsize(dest))})")
        return dest

    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "larcolab"})
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as out:
        total = resp.headers.get("Content-Length")
        if total:
            print(f"  size: {_human(int(total))}")
        shutil.copyfileobj(resp, out)

    size = os.path.getsize(dest)
    if size < 1000:
        head = open(dest, "rb").read(200)
        if b"<html" in head.lower():
            os.remove(dest)
            raise RuntimeError(
                "The URL returned a web page, not a ROOT file. For Google "
                "Drive, make sure the file is shared with 'Anyone with the "
                "link'; very large Drive files show a virus-scan page that "
                "cannot be bypassed, so prefer Zenodo or CERNBox."
            )
    print(f"Saved to {dest} ({_human(size)})")
    return dest


def fetch_demo_file(url: str | None = None, n_events: int = 25,
                    force: bool = False) -> str:
    """Return a path to a usable data file.

    Downloads the configured sample file if there is one, and otherwise
    generates demo events locally.
    """
    url = url if url is not None else DEMO_URL
    if url:
        try:
            return fetch(url, force=force)
        except Exception as exc:
            print(f"Download failed ({exc}).\nFalling back to generated "
                  f"demo events.")

    os.makedirs(CACHE_DIR, exist_ok=True)
    # The version changes with the demo's content, so a stale one is not reused.
    dest = os.path.join(CACHE_DIR, "demo_events_v2.root")
    if os.path.exists(dest) and not force:
        print(f"Using existing demo file: {dest}")
        return dest

    from .demo import make_demo_file
    print(f"No sample URL configured — generating {n_events} demo events.")
    return make_demo_file(dest, n_events=n_events, verbose=False)


def unlock(path: str, password: str | None = None) -> str:
    """Return the path of a data file, decrypting it first if need be.

    `path` is the ROOT file. If only its encrypted copy, `path` + ".enc", is
    there (made by encrypt_data.sh), this asks for the password and writes
    the ROOT file next to it, so it is asked for once per file.
    """
    if os.path.exists(path):
        return path
    locked = path + ".enc"
    if not os.path.exists(locked):
        raise FileNotFoundError(f"Neither {path} nor {locked} exists.")
    if password is None:
        from getpass import getpass
        password = getpass(f"Password for {os.path.basename(path)}: ")

    tmp = path + ".tmp"
    try:
        done = subprocess.run(
            ["openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2",
             "-iter", "600000", "-md", "sha256",
             "-in", locked, "-out", tmp, "-pass", "stdin"],
            input=(password.strip() + "\n").encode(), capture_output=True)
        # A wrong password can slip past openssl; every ROOT file starts "root".
        good = done.returncode == 0
        if good:
            with open(tmp, "rb") as fh:
                good = fh.read(4) == b"root"
        if not good:
            raise ValueError("Wrong password. Run this cell again to retry.")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path
