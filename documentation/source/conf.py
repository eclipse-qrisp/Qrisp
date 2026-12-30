# ********************************************************************************
# * Copyright (c) 2026 the Qrisp authors
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************


# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import shutil
import sys
import warnings
from pathlib import Path

sys.path.insert(0, os.path.abspath("../../src/qrisp"))
sys.path.insert(0, os.path.abspath("_ext"))

# Treat Python warnings raised while building the docs as errors so that
# documentation regressions fail CI (Sphinx's ``-W`` only covers its own
# logger, not ``warnings.warn`` calls made by extensions such as numpydoc).
warnings.filterwarnings("error", message=r".*", category=UserWarning)
# numpydoc parses the raw docstring text and mistakes the dashed underline in
# printed circuit output (e.g. a "QuantumCircuit:" line inside a code block)
# for a section header, emitting a spurious "wrong underline length" warning.
# This is a false positive, so ignore it specifically.
warnings.filterwarnings(
    "ignore",
    message=r"potentially wrong underline length.*",
    category=UserWarning,
)
# os.fork() is flagged because JAX runs multiple threads; harmless here.
warnings.filterwarnings("ignore", message=r".*os\.fork.*", category=RuntimeWarning)

# -- Project information -----------------------------------------------------

project = ""
copyright = "2026, Qrisp developers"


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.

extensions = [
    "myst_nb",
    "sphinx.ext.autosummary",
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    # texext's math_dollar rewrites $...$ in docstrings/RST to :math:`...`; Sphinx core
    # (incl. sphinx.ext.mathjax) does not parse dollar-delimited math itself.
    "texext",
    "numpydoc",
    "sphinx_sitemap",
    "sphinx_copybutton",
    "sphinx_design",
    "sphinx_thebe",
    "sphinxcontrib.bibtex",
    "tutorial_authors",
    "dispatch_method_doc",
]

# Shared bibliography for citations across tutorials and RST pages.
bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"
# Each page has its own reference list, so the same key can legitimately
# appear in several local bibliographies.
suppress_warnings = [
    "bibtex.duplicate_citation",
    "bibtex.duplicate_label",
]

# Configure sphinx-copybutton to only copy input lines (with >>> prompts) and strip the prompts
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True
# Only copy lines that have prompts (input lines), automatically excluding output
copybutton_only_copy_prompt_lines = True

# Use Python for default highlighting:
highlight_language = "python"

# Use a preferred Pygments style (e.g., "sphinx" or "monokai"):
pygments_style = "sphinx"

imgmath_latex_preamble = r"\usepackage{braket}\n\usepackage{xcolor}"

thebe_config = {
    "repository_url": "https://github.com/fraunhoferfokus/Qrisp",
    "repository_branch": "thebe_branch",
}


imgmath_use_preview = True
# github_username = 'positr0nium'
github_repository = "https://github.com/eclipse-qrisp/Qrisp"

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "**/.ipynb_checkpoints",
    "_static/**",
]

# Changelogs of released versions are frozen and no longer edited, so do not
# check their (increasingly stale) external links. ``_static`` holds assets,
# not documentation pages, so its notebooks are not checked either.
linkcheck_exclude_documents = [
    r"^general/changelog/0\.",
    r"^general/imprint$",
    r"^_static/",
]

# The publisher sites below reject automated requests (403/401), so their links
# cannot be verified. Internal cross-references use Sphinx roles (``:doc:`` /
# ``:ref:``), which are validated at build time, so they must not be ignored
# here.
linkcheck_ignore = [
    r"^https://dl\.acm\.org/",
    r"^https://journals\.aps\.org/",
    r"^https://link\.aps\.org/",
    r"^https?://(?:dx\.)?doi\.org/",
    r"^https://www\.cambridge\.org/de/",
    r"^https://www\.sciencedirect\.com/",
    r"^https://www\.mdpi\.com/",
    r"^https://www\.researchgate\.net/",
    r"^https://resonance\.meetiqm\.com/",
    # Linked from the Windows/WSL note in general/tutorial/H2.ipynb.
    r"^https://harshityadav95\.medium\.com/",
    r"^https://iopscience\.iop\.org/",
]

# Some journal sites (e.g. quantum-journal.org) occasionally time out from CI
# runners; retry before reporting a link as broken.
linkcheck_retries = 3

# Map external documentation inventories so that cross-references to Python
# standard-library symbols (e.g. :exc:`RuntimeError`, :class:`~collections.abc.Mapping`)
# resolve to clickable links pointing at the official Python 3 documentation.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
    "smartquotes",
]
myst_heading_anchors = 4

# Tutorial notebooks are shipped with pre-rendered outputs; executing them during
# the docs build would require optional dependencies and can time out on large
# tutorials.
nb_execution_mode = "off"
nb_execution_timeout = 60

master_doc = "index"

html_baseurl = "https://qrisp.eu"

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#


html_context = {
    # ...
    "default_mode": "light"
}


html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "announcement": (
        "🌟 Join us for the "
        '<a href="https://qrisp.eu/general/community_day.html">Eclipse Qrisp Community Day</a>'
        " on October 29th, 2026 in Berlin &mdash; "
        '<a href="https://luma.com/56k6pve5">register now</a>! 🌟'
    ),
    "collapse_navigation": True,
    "navigation_depth": 4,
    "header_links_before_dropdown": 4,
    "show_prev_next": False,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/eclipse-qrisp/Qrisp",
            "icon": "fab fa-github-square",
        },
    ],
    "logo": {
        "image_dark": "_static/logo_white.png",
    },
    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "enable_search_shortcuts": True,
    "search_bar_text": "Search the docs... ",
    # "navbar_align": "content",
    "pygments_light_style": "lovelace",
    "pygments_dark_style": "monokai",
    "secondary_sidebar_items": [
        "page-toc.html",
        "discord_link.html",
        "dynamic_sidebar.html",
        "thebe_button.html",
    ],
}
html_sidebars = {
    "**": ["sidebar-nav-bs"],
    "index": [],
    "install": [],
    "community_day": [],
    # "tutorial": [],
    "tutorial/*": ["sidebar-nav-bs"],
    "auto_examples/index": [],
}

autodoc_default_options = {
    "members": False,
    "member-order": "bysource",
    "special-members": None,
    "undoc-members": False,
    "exclude-members": None,
}
autosummary_generate = True
numpydoc_show_class_members = False

# Optional runtime dependencies that are documented but not part of the
# ``docs`` extra. Mock them so autodoc can import the wrapped modules without
# the real package installed (and without emitting import warnings).
autodoc_mock_imports = ["stim", "cudaq"]

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# Removes the sphinx integrated option to see the page source
html_show_sourcelink = False

html_favicon = "../../logo/qrisp_favicon.png"

# html_logo = "../../logo/logo_extended.png"
html_logo = "../../logo/qrisp_logo.png"


add_module_names = False

html_css_files = [
    "css/custom09.css",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}
# Adds 'Edit on gitlab' in the upper right corner
# html_context = {
#     "display_gitlab": True, # Integrate Gitlab
#     "gitlab_repo": "Qrisp Compiler", # Repo name
#     "conf_py_path": "/source/", # Path in the checkout to the docs root
# }

html_extra_path = ["_extra"]  # copies contents of docs/_extra/ to _build/html/


# myst-nb does not copy source notebooks into the HTML output like nbsphinx
# did, but the sidebar's "Download Jupyter Notebook" links point to those paths.
# Copy the source notebooks after a successful HTML build (with their committed
# outputs, since notebook execution is off). If execution is enabled later,
# copy the executed notebooks from jupyter_execute instead.
def copy_notebooks(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    srcdir = Path(app.srcdir)
    outdir = Path(app.outdir)
    for notebook in srcdir.rglob("*.ipynb"):
        if "_static" in notebook.parts or ".ipynb_checkpoints" in notebook.parts:
            continue
        target = outdir / notebook.relative_to(srcdir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(notebook, target)


def setup(app):
    app.connect("build-finished", copy_notebooks)
