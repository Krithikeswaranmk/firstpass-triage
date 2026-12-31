"""Create or update the Hugging Face Space that hosts the demo."""
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
api = HfApi(token=os.environ["HF_TOKEN"])
repo = f"{api.whoami()['name']}/firstpass"
api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
# Only the two model keys go to the Space. The Hugging Face token can write to the account, so it stays in GitHub.
for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
    if os.environ.get(key):
        api.add_space_secret(repo, key, os.environ[key])
with tempfile.TemporaryDirectory() as d:
    for name in ("firstpass", "web", "reports"):
        shutil.copytree(ROOT / name, Path(d) / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "Dockerfile"):
        shutil.copy(ROOT / name, d)
    shutil.copy(ROOT / "deploy/README.md", Path(d) / "README.md")
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=d, commit_message="Update demo", delete_patterns="*")
print(f"https://huggingface.co/spaces/{repo}")
