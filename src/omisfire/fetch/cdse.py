"""Copernicus Data Space Ecosystem (CDSE): download Sentinel-3 and Sentinel-5P products by exact name.

Credentials come from the environment variables CDSE_USERNAME and CDSE_PASSWORD. They are only
needed when a product is missing locally, and they are never printed or written to disk.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urljoin

import requests

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products({id})/$value"
CHUNK = 1 << 20


def get_token() -> str:
    """Access token from the password grant with the public client."""
    user, password = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
    if not user or not password:
        raise RuntimeError("Set CDSE_USERNAME and CDSE_PASSWORD to download missing products from CDSE.")
    response = requests.post(TOKEN_URL, data={"grant_type": "password", "client_id": "cdse-public",
                                              "username": user, "password": password}, timeout=60)
    response.raise_for_status()
    return response.json()["access_token"]


def find_product_id(name: str) -> tuple[str, str]:
    """CDSE product UUID and full product name (with .SEN3 / .nc suffix) for an exact product name."""
    response = requests.get(CATALOGUE_URL, params={"$filter": f"startswith(Name,'{name}')"}, timeout=60)
    response.raise_for_status()
    matches = response.json().get("value", [])
    if len(matches) != 1:
        raise LookupError(f"expected exactly one CDSE product named {name}, found {len(matches)}")
    return matches[0]["Id"], matches[0]["Name"]


def download(product_uuid: str, target: Path, token: str) -> None:
    """Stream a product to disk, following redirects by hand so the Authorization header is kept."""
    url = DOWNLOAD_URL.format(id=product_uuid)
    headers = {"Authorization": f"Bearer {token}"}
    session = requests.Session()
    for _ in range(5):
        response = session.get(url, headers=headers, allow_redirects=False, stream=True, timeout=120)
        if response.status_code in (301, 302, 303, 307, 308):
            url = urljoin(url, response.headers["Location"])
            continue
        response.raise_for_status()
        partial = target.with_suffix(target.suffix + ".part")
        with open(partial, "wb") as f:
            for chunk in response.iter_content(CHUNK):
                f.write(chunk)
        partial.replace(target)
        return
    raise RuntimeError(f"too many redirects downloading {target.name}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def record_checksum(checksums_path: Path, product_file: Path) -> str:
    """SHA-256 of a downloaded file, computed once and kept in checksums.json next to the raw data."""
    checksums = load_checksums(checksums_path)
    if product_file.name not in checksums:
        checksums[product_file.name] = sha256_file(product_file)
        checksums_path.write_text(json.dumps(checksums, indent=1, sort_keys=True), encoding="utf-8")
    return checksums[product_file.name]


def fetch_products(names: list[str], out_dir: Path, suffix: str, checksums_path: Path) -> None:
    """Download every named product that is not already in out_dir, then record its checksum."""
    out_dir.mkdir(parents=True, exist_ok=True)
    token = None
    for name in names:
        target = out_dir / f"{name}{suffix}"
        if not target.exists():
            token = token or get_token()
            product_uuid, full_name = find_product_id(name)
            print(f"  downloading {full_name}")
            download(product_uuid, target, token)
        record_checksum(checksums_path, target)
