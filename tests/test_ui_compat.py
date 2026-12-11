import inspect

import pytest

from services.ui_compat import fill_width


def new_style_button(label, key=None, width="content", use_container_width=None): ...
def new_style_image(image, width="content", use_container_width=None): ...
def old_button(label, key=None, use_container_width=False): ...                      # no `width` at all
def old_image(image, width: int | None = None, use_container_width=False): ...      # int-pixel width


def test_new_streamlit_gets_the_non_deprecated_spelling():
    assert fill_width(new_style_button) == {"width": "stretch"}
    assert fill_width(new_style_image) == {"width": "stretch"}


def test_old_streamlit_gets_use_container_width():
    assert fill_width(old_button) == {"use_container_width": True}
    assert fill_width(old_image) == {"use_container_width": True}   # int `width` must NOT get "stretch"


def test_unintrospectable_widget_falls_back_safely():
    assert fill_width(print) == {"use_container_width": True}
    assert fill_width(object()) == {"use_container_width": True}


def test_matches_the_installed_streamlit():
    """Self-consistency against the real library: whatever kwarg it picks must
    be one the installed widgets accept."""
    st = pytest.importorskip("streamlit")
    for widget in (st.image, st.button, st.download_button):
        (kwarg,) = fill_width(widget)
        assert kwarg in inspect.signature(widget).parameters


def test_installed_streamlit_that_supports_stretch_is_detected():
    st = pytest.importorskip("streamlit")
    default = inspect.signature(st.button).parameters.get("width")
    if default is not None and isinstance(default.default, str):
        assert fill_width(st.button) == {"width": "stretch"}
        assert fill_width(st.image) == {"width": "stretch"}
