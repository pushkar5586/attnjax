"""Sphinx configuration for attnjax."""

import os
import sys
import inspect
import re
import importlib

# Make the package importable without needing `pip install -e .` first.
# conf.py lives in sphinx_docs/, the package source lives in ../attnjax.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

project = "attnjax"
copyright = "2026, Pushkar Agrawal"
author = "Pushkar Agrawal"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",      # pulls docstrings from your code
    "sphinx.ext.napoleon",     # lets autodoc understand Google/NumPy style docstrings
    "sphinx.ext.viewcode",     # adds a "view source" link per documented object
    "sphinx.ext.intersphinx",  # lets you link out to numpy's/jax's own docs by name
    "sphinx.ext.mathjax",      # lets you write math equations in latex format
    "sphinx.ext.autosummary",  # it walks a package's actual folder structure and generates one page per
                               # submodule/subpackage automatically, at any depth, without you hand-writing a
                               # directive per file. It's what NumPy, SciPy, and pandas use for this.

    "nbsphinx",                # render .ipynb notebooks in Examples sections
    "sphinx_copybutton",       # copy-to-clipboard button on code blocks
]

# Napoleon settings: your docstrings are Google-style.
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True

autosummary_generate = True  # build the per-module stub pages at build time

nbsphinx_execute = "never"

# Show parameter/return types inline in the description rather than a
# separate signature block — reads more like prose.
autodoc_typehints = "description"
autodoc_member_order = "bysource"

autodoc_default_options = {
    "members": True,
    "special-members": "__call__",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "flax": ("https://flax.readthedocs.io/en/latest/", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

html_theme = "furo"
html_static_path = ["_static"]
html_title = "attnjax"


def fix_nnx_signatures(app, what, name, obj, options, signature, return_annotation):
    """Replace the ``(*args, **kwargs)`` that nnx.Module subclasses report.

    ``nnx.Module`` wraps ``__init__``, so autodoc sees the wrapper's signature
    instead of the real one. Dig the first real ``__init__`` out of the MRO and
    use its signature (minus ``self``).
    """
    if what != "class" or signature != "(*args, **kwargs)":
        return None

    for base in obj.__mro__:
        if "__init__" in base.__dict__:
            init_func = base.__dict__["__init__"]
            try:
                sig = inspect.signature(init_func)
            except (TypeError, ValueError):
                continue
            params = list(sig.parameters.values())[1:]  # drop `self`
            return (str(sig.replace(parameters=params)), return_annotation)
        if base is object:
            break

    return ("()", return_annotation)


def setup(app):
    app.connect("autodoc-process-signature", fix_nnx_signatures)


def sort_by_source(module_name, names):
    """Sort names by where they're defined in the module's source file."""
    module = importlib.import_module(module_name)
    source_file = inspect.getsourcefile(module)
    if source_file is None:
        return sorted(names)
    with open(source_file) as f:
        source = f.read()

    def line_no(name):
        match = re.search(rf"^(class|def)\s+{re.escape(name)}\b", source, re.MULTILINE)
        return match.start() if match else len(source)

    return sorted(names, key=line_no)


autosummary_context = {
    "sort_by_source": sort_by_source,
}
