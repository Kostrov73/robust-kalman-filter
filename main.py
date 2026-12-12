
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_experiment import run


if __name__ == "__main__":
    run(ROOT / "config.json")
