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

"""Sphinx directive for documenting individual methods of a method-dispatched API.

Usage in an ``.rst`` page::

    .. autodispatchmethod:: qrisp.block_encodings.constructors.from_array.dictionary.build_from_dictionary
       :name: BlockEncoding.from_array
       :method: dictionary

This renders a ``.. py:classmethod::`` (with ``:no-index:`` to avoid colliding with
the main entry point) whose signature shows the public call form
``BlockEncoding.from_array(A, method='dictionary', ...)`` and whose body is pulled
directly from the target function's docstring, processed through ``numpydoc``
and all other ``autodoc-process-docstring`` hooks.
"""

from __future__ import annotations

import importlib
import inspect

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective
from sphinx.util.inspect import stringify_signature


class _AutodocOptions(dict):
    """Minimal dict/attribute options container compatible with ``autodoc-process-docstring`` listeners."""

    def __getattr__(self, name: str):
        return self.get(name)


def _import_object(dotted_path: str):
    """Import an attribute from a dotted ``module.attr`` path."""
    module_path, _, attr_name = dotted_path.rpartition(".")
    if not module_path:
        raise ValueError(f"Expected a fully qualified 'module.func' path, got {dotted_path!r}.")
    module = importlib.import_module(module_path)
    return getattr(module, attr_name)


def _build_public_signature(func, method_arg: str, method_value: str, directive_type: str) -> str:
    """Construct the public call signature for a dispatched method implementation."""
    sig = inspect.signature(func)
    params = list(sig.parameters.values())

    if directive_type in ("classmethod", "method") and params and params[0].name in ("cls", "self"):
        params = params[1:]

    method_param = inspect.Parameter(
        method_arg,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        default=method_value,
    )
    insert_at = 1 if params else 0
    params.insert(insert_at, method_param)

    public_sig = sig.replace(parameters=params)
    return stringify_signature(public_sig, unqualified_typehints=True)


class AutoDispatchMethodDirective(SphinxDirective):
    """Document a single ``method=...`` implementation of a dispatched entry point."""

    required_arguments = 1
    optional_arguments = 0
    final_argument_whitespace = False
    option_spec = {
        "name": directives.unchanged_required,
        "method": directives.unchanged_required,
        "method-arg": directives.unchanged,
        "directive": directives.unchanged,
    }

    def run(self) -> list[nodes.Node]:
        """Parse and return the rendered Sphinx nodes for the dispatched method."""
        target_path = self.arguments[0].strip()
        display_name = self.options["name"].strip()
        method_value = self.options["method"].strip()
        method_arg = self.options.get("method-arg", "method").strip()
        directive_type = self.options.get("directive", "classmethod").strip()

        func = _import_object(target_path)
        sig_str = _build_public_signature(func, method_arg, method_value, directive_type)

        doc = inspect.getdoc(func) or ""
        lines = doc.splitlines()

        options = _AutodocOptions(noindex=True)
        self.env.app.emit(
            "autodoc-process-docstring",
            directive_type,
            display_name,
            func,
            options,
            lines,
        )

        rst_lines = [
            f".. py:{directive_type}:: {display_name}{sig_str}",
            "   :no-index:",
            "",
        ]
        for line in lines:
            rst_lines.append(f"   {line}" if line else "")

        container = nodes.Element()
        source = self.state.document.current_source or f"<autodispatchmethod {target_path}>"
        self.state.nested_parse(StringList(rst_lines, source=source), self.content_offset, container)
        return container.children


def setup(app):
    """Register the ``autodispatchmethod`` directive with Sphinx."""
    app.add_directive("autodispatchmethod", AutoDispatchMethodDirective)
    return {
        "version": "1.0",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }

