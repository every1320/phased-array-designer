"""Streamlit entry point (run straight from the repository or deploy to Streamlit Community Cloud).

    streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from padesigner.gui import main  # noqa: E402

main()
