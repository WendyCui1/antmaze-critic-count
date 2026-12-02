"""Acquire and verify the original D4RL AntMaze Large Play v2 release."""
import argparse
import fcntl
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from antmaze_data import load_data, verify_dataset_identity, version_number


ROOT = "https://rail.eecs.berkeley.edu/datasets/offline_rl"
STEM = "Ant_maze_hardest-maze_noisy_multistart_True_multigoal_False_sparse"
URLS = {2: f"{ROOT}/ant_maze_v2/{STEM}_fixed.hdf5"}
SIZES = {2: 230880653}


def verify(path, version):
    if path.stat().st_size != SIZES[version]:
        raise ValueError(f"unexpected size for {path.name}: {path.stat().st_size}")
    digest = verify_dataset_identity(path, version)
    diagnostics = load_data(path, version).diagnostics
    return {"dataset": f"antmaze-large-play-v{version}", "url": URLS[version],
            "sha256": digest, "size_bytes": path.stat().st_size,
            "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "Fu, Kumar, Nachum, Tucker, and Levine (2020), D4RL",
            "license_notice": "https://github.com/Farama-Foundation/D4RL#licenses",
            "schema": diagnostics}


def prepare(directory, version, verify_only):
    path = directory / f"antmaze-large-play-v{version}.hdf5"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if verify_only or path.exists():
            manifest = verify(path, version)
        else:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as dst:
                temporary = Path(dst.name)
            try:
                print(f"Downloading {URLS[version]}", file=sys.stderr, flush=True)
                with urlopen(URLS[version], timeout=90) as src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=2**20)
                manifest = verify(temporary, version)
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        meta = path.with_suffix(".manifest.json")
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as dst:
            json.dump(manifest, dst, indent=2, sort_keys=True)
            dst.write("\n")
        os.replace(dst.name, meta)
        print(f"{path}  {manifest['sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="antmaze-large-play", choices=["antmaze-large-play"])
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--versions", nargs="+", default=["v2"], choices=["v2"])
    parser.add_argument("--verify-only", action="store_true", help="validate existing files without downloading")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for version in args.versions:
        prepare(args.output_dir, version_number(version), args.verify_only)


if __name__ == "__main__":
    main()
