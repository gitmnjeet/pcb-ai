"""
Streamlit version compatibility helpers (no Streamlit import, so unit-testable).

fill_width(widget)
------------------
"Make this widget fill its container" is spelled differently across Streamlit
releases:

  newer  width="stretch"           (use_container_width is deprecated and slated
                                    for removal, so it warns today and will break)
  older  use_container_width=True  (the only spelling that exists)

requirements.txt allows both, so the right keyword is chosen per widget from its
own signature instead of from a version string.

Detection: in releases that understand "stretch", `width` is a string-valued
option whose default is "content". Older releases either have no `width`
parameter at all (st.button, st.download_button) or an integer-pixel one that
defaults to None (st.image). Checking the annotation instead does not work: it
is just the alias name 'Width'.
"""

from __future__ import annotations

import inspect


def fill_width(widget) -> dict:
    try:
        default = inspect.signature(widget).parameters["width"].default
    except (KeyError, TypeError, ValueError):
        default = None

    if isinstance(default, str):
        return {"width": "stretch"}
    return {"use_container_width": True}
