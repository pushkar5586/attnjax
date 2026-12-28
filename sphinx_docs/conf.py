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
html_css_files = ["custom.css"]
html_js_files = ["external-links.js"]

# Syntax highlighting that matches the theme in either mode.
pygments_style = "friendly"
pygments_dark_style = "nord"

html_theme_options = {
    # Brand accents; the landing page builds on these via _static/custom.css.
    "light_css_variables": {
        "color-brand-primary": "#1d4ed8",
        "color-brand-content": "#1d4ed8",
    },
    "dark_css_variables": {
        "color-brand-primary": "#7aa2ff",
        "color-brand-content": "#7aa2ff",
    },
    # "Edit this page" / "View source" links point back at the repository.
    "source_repository": "https://github.com/pushkar5586/attnjax/",
    "source_branch": "main",
    "source_directory": "sphinx_docs/",
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/pushkar5586/attnjax",
            "html": (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" '
                'viewBox="0 0 16 16"><path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 '
                '3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37'
                '-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01'
                '1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64'
                '-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 '
                '2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 '
                '1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25'
                '.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.012 8.012 0 0016 '
                '8c0-4.42-3.58-8-8-8z"></path></svg>'
            ),
            "class": "",
        },
    ],
}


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


def show_toc_on_titleless_pages(app, pagename, templatename, context, doctree):
    """Opt the landing page back into Furo's "On this page" panel.

    Furo decides whether to show the right-hand table of contents with
    ``has_not_enough_items_to_show_toc()``, which reads a document's toctree as
    ``toctree[0][1]`` — that is, it expects a single top-level title node whose
    children are the page's sections. The landing page has no reStructuredText
    title (it builds its own hero in raw HTML instead), so its top-level
    entries are the sections themselves, the lookup raises ``IndexError``, and
    Furo concludes there is nothing worth showing.

    The page does have a perfectly good table of contents, so hand it back.
    Runs at a late priority so it lands after Furo's own page-context handler,
    whichever order the theme happens to be set up in.
    """
    if context.get("toc") and pagename in {"index"}:
        context["furo_hide_toc"] = False


def setup(app):
    app.connect("autodoc-process-signature", fix_nnx_signatures)
    app.connect("html-page-context", show_toc_on_titleless_pages, priority=900)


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
