#!/usr/bin/env python3
"""Rebuild every attnjax doc figure into ``sphinx_docs/_static``.

    python sphinx_docs/diagrams/make_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_core_diagrams  # noqa: E402
import make_edtransformer_diagram  # noqa: E402

if __name__ == "__main__":
    make_edtransformer_diagram.main()
    make_core_diagrams.main()
