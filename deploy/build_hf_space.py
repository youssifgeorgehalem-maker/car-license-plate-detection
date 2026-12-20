"""Create a minimal, dataset-free folder ready to upload as a Gradio Space."""

import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "deploy" / "huggingface"


def main():
    local_appdata = Path.home() / "AppData" / "Local"
    temp_root = local_appdata / "Temp" / "opencode"
    temp_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="plate-detector-space-",
                                   dir=temp_root))

    shutil.copy2(TEMPLATE / "README.md", output / "README.md")
    shutil.copy2(TEMPLATE / "requirements.txt", output / "requirements.txt")
    shutil.copytree(ROOT / "app", output / "app",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "src", output / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "configs", output / "configs",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    print(f"Prepared public Space package: {output}")
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        print(f"  {path.relative_to(output)}")


if __name__ == "__main__":
    main()
