"""Download dicta-il/DictaLM-3.0-1.7B-Instruct locally into models/dictalm-3.0-1.7b-instruct/.

Once downloaded, all Phase 8 generative LLM experiments (Tasks 1, 2, 3) execute
100% locally and offline on CPU with full reproducibility.
"""

from __future__ import annotations

from pathlib import Path
from huggingface_hub import snapshot_download

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
LOCAL_DIR = Path("models/dictalm-3.0-1.7b-instruct")


def main() -> None:
    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id=MODEL_ID, local_dir=str(LOCAL_DIR))
    print(f"Downloaded {MODEL_ID} -> {path}")


if __name__ == "__main__":
    main()
