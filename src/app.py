"""Launch the Flask scoring service (the application itself lives in app/app.py)."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "app" / "app.py"), run_name="__main__")
