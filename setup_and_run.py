"""
=============================================================
FILE: setup_and_run.py
PURPOSE: One-click setup — generates data, trains the model,
         and launches the Streamlit app.

Run with: python setup_and_run.py
=============================================================
"""

import subprocess
import sys
import os


def run(cmd: str, desc: str):
    print(f"\n{'='*55}")
    print(f"  {desc}")
    print(f"{'='*55}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Failed: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("\n🛒  ShopSmart AI — Setup & Launch")
    print("=" * 55)

    # 1. Generate dataset
    run("python script/generate_dataset.py",
        "Step 1/3 · Generating synthetic dataset...")

    # 2. Train model
    run("python model/train_model.py",
        "Step 2/3 · Training Random Forest model...")

    # 3. Launch Streamlit
    run("streamlit run frontend/app.py",
        "Step 3/3 · Launching Streamlit app...")
