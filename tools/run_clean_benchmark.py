import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.benchmark import run_benchmark

asyncio.run(
    run_benchmark(
        dataset_dir="dataset_clean/dataset_clean",
        out_dir="eval_results_clean",
        concurrency=2,
        limit=None,
    )
)
