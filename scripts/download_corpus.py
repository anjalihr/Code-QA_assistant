"""Sparse-clone only the JavaScript docs from mdn/content (the full repo is huge)."""
import subprocess
import sys

import config


def run(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    dest = config.CORPUS_DIR
    if dest.exists():
        print(f"{dest} already exists, skipping clone. Delete it to re-download.")
    else:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        print("Cloning mdn/content (sparse, JS docs only)...")
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", config.CORPUS_REPO, str(dest))
        run("git", "-C", str(dest), "sparse-checkout", "set", "files/en-us/web/javascript")

    if not config.JS_DOCS_DIR.exists():
        sys.exit(f"Expected {config.JS_DOCS_DIR} but it's missing. Delete {dest} and retry.")

    sha = run("git", "-C", str(dest), "rev-parse", "HEAD")
    (config.DATA_DIR / "CORPUS_VERSION.txt").write_text(f"mdn/content @ {sha}\n")
    n = sum(1 for _ in config.JS_DOCS_DIR.rglob("*.md"))
    print(f"Done: {n} markdown files at commit {sha[:10]}")


if __name__ == "__main__":
    main()
