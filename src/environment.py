import json
import platform
import psutil
from datetime import datetime
from pathlib import Path
import sklearn
import pandas as pd
import numpy as np
import torch
import transformers

def dump_environment_info(output_path: str = "artifacts/environment.json") -> dict:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    cpu_freq = psutil.cpu_freq()
    cpu_info = {
        "processor": platform.processor(),
        "cores_physical": psutil.cpu_count(logical=False),
        "cores_logical": psutil.cpu_count(logical=True),
        "max_freq_mhz": cpu_freq.max if cpu_freq else None
    }
    
    ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    
    gpu_info = {
        "available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
    }
    
    env_data = {
        "timestamp": datetime.now().isoformat(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine()
        },
        "python": {
            "version": platform.python_version(),
            "compiler": platform.python_compiler(),
            "implementation": platform.python_implementation()
        },
        "hardware": {
            "cpu": cpu_info,
            "ram_total_gb": ram_gb,
            "gpu": gpu_info
        },
        "packages": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__
        }
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(env_data, f, indent=2, ensure_ascii=False)
        
    return env_data

if __name__ == "__main__":
    env = dump_environment_info()
    print("Environment dumped to artifacts/environment.json")

