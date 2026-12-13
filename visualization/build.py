"""Run the post-training analysis from the original experiment archive."""
from pathlib import Path
import os
import subprocess
import sys

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    (folder.parent / "deliverables").mkdir(exist_ok=True)
    for stage in ("statistical_analysis", "generate_main_figures", "generate_appendix_figures",
                  "generate_tables", "generate_framework"):
        subprocess.run([sys.executable, str(folder / (stage + ".py"))], cwd=folder.parent,
                       env={**os.environ, "OPENBLAS_NUM_THREADS": "3"}, check=True)
