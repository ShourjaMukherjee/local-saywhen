"""Download eot-bench parquet files (anonymous) into data/eot-bench-data."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "livekit/eot-bench-data"
# The revision behind the published eot-bench outputs.
REVISION = "ae834af9e9bddf73d1f550c190aaeb99bf31f523"
DEST = Path(__file__).resolve().parents[1] / "data" / "eot-bench-data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("languages", nargs="*", default=["en", "hi"])
    args = parser.parse_args()

    files = HfApi(token=False).list_repo_tree(
        REPO, repo_type="dataset", revision=REVISION, path_in_repo="data", recursive=True
    )
    sizes = {f.path: f.size for f in files if f.path.endswith(".parquet")}
    for lang in args.languages:
        wanted = sorted(p for p in sizes if p.startswith(f"data/{lang}/"))
        if not wanted:
            parser.error(f"unknown language: {lang}")
        for path in wanted:
            state = "present" if (DEST / path).exists() else "downloading"
            print(f"{state}: {path} ({sizes[path] / 1e6:.0f} MB)")
            hf_hub_download(
                REPO, path, repo_type="dataset", revision=REVISION, local_dir=DEST, token=False
            )
    hf_hub_download(
        REPO, "README.md", repo_type="dataset", revision=REVISION, local_dir=DEST, token=False
    )


if __name__ == "__main__":
    main()
