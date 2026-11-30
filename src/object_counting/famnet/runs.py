from datetime import datetime
from itertools import count
from pathlib import Path
import re


RUN_ROOT = Path("runs/famnet")
CHECKPOINT = "FamNet.pth"


def new_checkpoint(root: Path = RUN_ROOT) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for index in count():
        directory = root / (timestamp if index == 0 else f"{timestamp}-{index}")
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            continue
        return directory / CHECKPOINT


def latest_checkpoint(root: Path = RUN_ROOT) -> Path:
    candidates = []
    for path in root.glob(f"*/{CHECKPOINT}"):
        match = re.fullmatch(r"(\d{8}-\d{6})(?:-(\d+))?", path.parent.name)
        if match and path.is_file():
            candidates.append((match[1], int(match[2] or 0), path))
    if candidates:
        return max(candidates)[2]
    legacy = root / CHECKPOINT
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(f"No FamNet checkpoint under {root}. Train first or pass --checkpoint.")
