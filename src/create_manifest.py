from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.data_utils import build_split_manifest


if __name__ == "__main__":
    manifest, summary = build_split_manifest()
    print(summary)
