import sys
from pathlib import Path

tests_unit_dir = Path(__file__).resolve().parent
repo_root = tests_unit_dir.parent.parent
backend_dir = repo_root / "backend"

for p in (repo_root, backend_dir, tests_unit_dir):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
