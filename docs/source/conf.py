"""Build the manual from the public settings without importing torch or starting a job."""

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from chess_ai_studio.config import PROFILES, Benchmark, Settings, TrainConfig  # noqa: E402

project = "Chess AI Studio"
release = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
version = release
extensions = ["sphinx.ext.mathjax", "sphinx-mathjax-offline"]
html_theme = "sphinx_rtd_theme"
html_title = f"{project} {release} manual"
html_theme_options = {
    "style_nav_header_background": "#16493d",
    "navigation_depth": 3,
    "collapse_navigation": False,
    "titles_only": True,
    "prev_next_buttons_location": "bottom",
}
html_static_path = ["_static"]
html_css_files = ["studio.css"]
html_js_files = ["examples.js"]
html_show_sourcelink = False
# Browsers block the extra fetch for snippets when users open HTML from disk.
html_show_search_summary = False
html_show_copyright = False
html_copy_source = False
html_use_index = True
nitpicky = True
smartquotes = False
highlight_language = "none"


def display(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (int, float)):
        return f"{int(value):,}" if value == int(value) else str(value)
    return str(value)


def describe(field):
    """Render the schema's simple limits. Cross-field constraints are explained in prose."""
    default = field["default"]
    if default == []:
        return "**automatic**"
    if default == "":
        return "**unset**"
    text = f"**{display(default)}**"
    if "const" in field:
        return text + " (fixed)"
    if "enum" in field:
        return text + " · " + " / ".join(field["enum"])
    if "minimum" in field:
        text += " · " + display(field["minimum"]) + " to " + display(field["maximum"])
    if "exclusiveMinimum" in field:
        text += " · > " + display(field["exclusiveMinimum"]) + " to " + display(field["maximum"])
    if "multipleOf" in field:
        text += " in steps of " + display(field["multipleOf"])
    return text


def settings_substitutions():
    pages = Path(__file__).parent
    reference = (pages / "parameters.rst").read_text(encoding="utf-8")
    for group, model in (("train", TrainConfig), ("eval", Benchmark), ("app", Settings)):
        for name, field in model.model_json_schema()["properties"].items():
            if "$ref" in field:
                continue
            tag = f"|{group}.{name}|"
            if reference.count(tag) != 1:
                raise ValueError(f"Document {tag} once in parameters.rst")
            yield f".. {tag} replace:: {describe(field)}"
    for profile, config in PROFILES.items():
        fields = ("blocks", "channels", "simulations", "batch", "capacity", "games")
        for name in fields:
            yield f".. |{profile}-{name}| replace:: {display(getattr(config, name))}"


rst_epilog = "\n".join(settings_substitutions())
