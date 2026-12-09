"""Rebuild data/ (not versioned) from public sources.

    python scripts/fetch_data.py            # everything (about 760 MB)
    python scripts/fetch_data.py --only vectors|repo|swcpq

- data/assistant-axis-vectors/  Lu et al. 2026 released role, trait, axis and default vectors (MIT), from Hugging Face
- data/assistant-axis-repo/src/ the paper's code and data: role prompts and extraction questions (MIT), from GitHub
- data/swcpq/                   Open-Source Psychometrics SWCPQ aggregated character ratings (CC BY-NC-SA 4.0)
"""
import argparse, os, subprocess, urllib.request, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SWCPQ_URL = "https://openpsychometrics.org/tests/characters/data/SWCPQ-Features-Aggregated-Dataset-January2025.zip"


def vectors():
    from huggingface_hub import snapshot_download
    snapshot_download("lu-christina/assistant-axis-vectors", repo_type="dataset",
                      local_dir=os.path.join(DATA, "assistant-axis-vectors"),
                      allow_patterns=["README.md", "*/assistant_axis.pt", "*/default_vector.pt", "*/role_vectors/*",
                                      "gemma-2-27b/trait_vectors/*"])


def repo():
    dest = os.path.join(DATA, "assistant-axis-repo", "src")
    if os.path.isdir(dest):
        print("repo already present:", dest)
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/safety-research/assistant-axis.git", dest], check=True)


def swcpq():
    d = os.path.join(DATA, "swcpq")
    os.makedirs(d, exist_ok=True)
    z = os.path.join(d, os.path.basename(SWCPQ_URL))
    if not os.path.exists(z):
        req = urllib.request.Request(SWCPQ_URL, headers={"User-Agent": "research-data-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(z, "wb") as f:
            f.write(r.read())
    zipfile.ZipFile(z).extractall(os.path.join(d, "extracted"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["vectors", "repo", "swcpq"])
    a = ap.parse_args()
    for name, fn in (("vectors", vectors), ("repo", repo), ("swcpq", swcpq)):
        if a.only in (None, name):
            print("fetching", name)
            fn()
    print("data ready in", DATA)
