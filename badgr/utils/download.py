"""Fetch only the release files needed by the current BADGR command."""
from hashlib import file_digest
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

from badgr.utils.paths import env_path


WEIGHTS = {
    "zind": ("fp60k_1k_ema.pt", "1OZ_2_e4EDK3N_M0IaHpILWSfiBpELzRO"),
    "rplan": ("rplan_ema_125k.pt", "1AxTHxnsM3ji6wyO_ONcWmTdGdJ6tiSqd"),
}
READER_REVISION = "ff0046ea3c2cc25876f536879ce662c07f71928c"
RPLAN_SOURCE_ZIP = "rplan_source.zip"
GROUND_TRUTH_ZIP = "zind_rplan_evaluation_ground_truth.zip"
LEGACY_GROUND_TRUTH_ZIP = "badgr_d2_scoring_v2.zip"
CHECKSUMS = {
    "fp60k_1k_ema.pt": "7cf2fb71e7f06cdc8e86f317825fd101f414178e142a165ac93988947391d142",
    "rplan_ema_125k.pt": "00f17438dbcee6b5e39fb89aceb0bc270311816cc575895de77a10f216a2b2ba",
    "zind_d2_v2.zip": "180533f7967dd3595635be18c31ece87ed8b4d28f92c3d96fe8a60bb249139ac",
    "rplan_d2_v2.zip": "538a7b1069baf92a87f025de8a8d5770b630a82c490c39bc4bcb6ae44f92b588",
    RPLAN_SOURCE_ZIP: "6f19561addf82f5d72f409f3e0993b53446d8665ee98f6fc1c5dfdffa4953609",
    GROUND_TRUTH_ZIP: "4402487157965264656dff5eea597b9196e32b52bb7ba6bfa3d2a3ec6d265479",
    "reader.tar.gz": "ebf10eaf94ff30aa953e3885c7083f3289fb8962154ba40f3f350640bb286454",
}
CHECKSUMS[LEGACY_GROUND_TRUTH_ZIP] = CHECKSUMS[GROUND_TRUTH_ZIP]


def ensure_checkpoint(dataset, path):
    name, drive_id = WEIGHTS[dataset]
    if path == env_path("BADGR_CHECKPOINTS") / name:
        ensure_download(path, source=drive_id)


def benchmark_inputs(dataset, path):
    """Custom configs may point to a directory, a legacy ZIP or another dataset version."""
    if path == env_path("BADGR_BENCHMARK") / f"{dataset}_d2_v2.zip":
        ensure_download(path, setting=f"{dataset.upper()}_BENCHMARK_URL")
        with ZipFile(path) as archive:
            write_file_once(path.with_suffix(".json"), archive.read("test.json"))
    return path


def scoring_source(dataset, source, exclude):
    """Prefer existing extracted references. Read verified release pickles directly from the ZIP."""
    root = env_path("BADGR_REFERENCES")
    if source != root / dataset or source.is_dir():
        return source, ""
    path = root / GROUND_TRUTH_ZIP
    legacy = root / LEGACY_GROUND_TRUTH_ZIP
    if not path.exists() and legacy.is_file():
        path = legacy
    ensure_download(path, setting="BADGR_SCORING_URL")
    if dataset == "zind" and exclude == root / "zind_eval_invalid.txt":
        with ZipFile(path) as archive:
            write_file_once(exclude, archive.read(exclude.name))
    return path, dataset


def download_rplan_source():
    """Fetch or verify the RPLAN training manifest and JSON archive."""
    path = env_path("BADGR_OUTPUTS") / RPLAN_SOURCE_ZIP
    ensure_download(path, setting="RPLAN_SOURCE_URL")
    return path


def download_rplan_reader(dest):
    source = f"https://codeload.github.com/sepidsh/Housegan-data-reader/tar.gz/{READER_REVISION}"
    path = dest / "reader.tar.gz"
    ensure_download(path, source=source)
    return path


def ensure_download(path, *, source=None, setting=None):
    """Verify the cache or publish a complete, verified file without overwriting local data."""
    if path.exists():
        verify_checksum(path)
        return
    if setting:
        source = os.getenv(setting, "").strip()
    if not source:
        raise ValueError(f"Missing {path}. Set {setting} in .env to the release link "
                         "or place the ZIP at that path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}", flush=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        try:
            download_file(source, pending)
        except OSError as exc:
            raise ValueError(f"Could not download {path.name}: {exc}") from exc
        verify_checksum(pending)
        if not publish_download(pending, path):
            verify_checksum(path)


def verify_checksum(path):
    if not path.is_file():
        raise ValueError(f"Expected a file at {path}")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != CHECKSUMS[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the source and file version.")


def download_file(source, target):
    url = urlparse(source)
    if url.scheme == "https" and url.hostname != "drive.google.com":
        with urlopen(source, timeout=60) as response, target.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        return

    import gdown

    if url.scheme == "https" and url.hostname == "drive.google.com":
        options = dict(url=source, fuzzy=True)
    elif re.fullmatch(r"[\w-]+", source):
        options = dict(id=source)
    else:
        raise ValueError(f"Expected an HTTPS link or Google Drive file ID for {target.name}")
    try:
        if not gdown.download(**options, output=str(target)):
            raise ValueError(f"Google Drive did not return {target.name}")
    except gdown.exceptions.FileURLRetrievalError as exc:
        raise ValueError(f"Cannot fetch {target.name}. Check Google Drive sharing and quota.") from exc


def publish_download(pending, path):
    """Make a complete file visible in one step, keeping any concurrent writer's copy."""
    try:
        path.hardlink_to(pending)
        return True
    except FileExistsError:
        return False


def write_file_once(path, content):
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as tmp:
            pending = Path(tmp) / path.name
            pending.write_bytes(content)
            if publish_download(pending, path):
                return
    if not path.is_file() or path.read_bytes() != content:
        raise ValueError(f"Conflicting local file {path}. Move it aside or choose another directory.")
