from pathlib import Path
import os, yaml

def load_config(path="config/config.yaml"):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if "SEED" in os.environ:
        cfg["data"]["random_state"] = int(os.environ["SEED"])
    if "OUTPUT_DIR" in os.environ:
        cfg["paths"]["output_dir"] = os.environ["OUTPUT_DIR"]
    return cfg

def ensure_output_dirs(output_dir):
    output_dir = Path(output_dir)
    for sub in ["figures", "tables", "checkpoints", "artifacts"]:
        (output_dir / sub).mkdir(parents=True, exist_ok=True)
    return output_dir
