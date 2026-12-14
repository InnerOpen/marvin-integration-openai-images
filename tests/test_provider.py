"""Tests for the OpenAI Images capability provider — no network."""

import base64
import logging
from datetime import date

import pytest
from marvin_integration_sdk import IntegrationContext, Response

from marvin_integration_openai_images import OpenAIImagesProvider
from marvin_integration_openai_images import provider as provider_module

_SUNBURST, _FLARE = "gpt-image-2.6-sunburst", "gpt-image-2.6-flare"
# What the stubbed account can use: it still lists shut-down ids, so the plugin's own refusal is what is under test.
_LISTED = ("gpt-image-1-mini", "gpt-image-2", _FLARE, _SUNBURST)


@pytest.fixture(autouse=True)
def today(monkeypatch):
    """Shutdown dates are compared with the clock: pin it, and let a test move it."""

    def on(day: date):
        monkeypatch.setattr(provider_module, "_today", lambda: day, raising=False)

    on(date(2026, 12, 14))
    return on


_LOG = logging.getLogger("test")
_FAKE_B64 = base64.b64encode(b"fake-png").decode()


class _StubHttp:
    def __init__(self, status=200, payload=None):
        self.status = status
        self.payload = payload if payload is not None else {"data": [{"b64_json": _FAKE_B64}]}
        self.last = None
        self.last_get = None

    def get(self, url, *, headers=None, timeout=15):
        import json as _json

        self.last_get = {"url": url, "headers": headers}
        if url.endswith("/v1/models"):
            return Response(
                status_code=200,
                content=_json.dumps({"data": [{"id": m} for m in ("gpt-4.1", *_LISTED)]}).encode(),
            )
        model = url.rsplit("/", 1)[1]
        if self.status == 401:
            return Response(status_code=401, content=b'{"error":"bad key"}')
        return Response(status_code=200 if model in _LISTED else 404, content=b"{}")

    def post(self, url, *, json=None, data=None, headers=None, timeout=15):
        import json as _json

        self.last = {"url": url, "json": json, "data": data, "headers": headers, "timeout": timeout}
        return Response(status_code=self.status, content=_json.dumps(self.payload).encode())


def _ctx(secret="sk-test", config=None, http=None):
    return IntegrationContext(config=config or {}, secret=secret, logger=_LOG, http=http or _StubHttp())


def test_advertises_image_generate_capability():
    action = OpenAIImagesProvider().actions[0]
    assert action.capability == "image.generate"
    assert action.requires_approval is True
    assert action.cost_hint == "paid"


def test_check_tries_the_key_and_the_models_availability():
    p = OpenAIImagesProvider()
    assert p.check(_ctx(secret=None))[0] == "unconfigured"
    assert p.check(_ctx(secret="nope"))[0] == "error"
    assert p.check(_ctx(config={"model": "gpt-image-2"})) == ("ok", None)
    status, why = p.check(_ctx(config={"model": "gpt-image-9"}))
    assert status == "error" and "gpt-image-9" in why and "List image models" in why
    status, why = p.check(_ctx(http=_StubHttp(status=401)))
    assert status == "error" and "rejected" in why


def test_list_models_is_free_and_says_whether_the_configured_model_is_usable():
    action = next(a for a in OpenAIImagesProvider.actions if a.key == "list_models")
    assert action.cost_hint == "free" and not action.requires_approval
    out = OpenAIImagesProvider().run_action("list_models", {}, _ctx(config={"model": "gpt-image-2"}))
    assert out == {"models": ["gpt-image-2", _FLARE, _SUNBURST], "configured": "gpt-image-2", "available": True}  # no shut-down one
    assert OpenAIImagesProvider().run_action("list_models", {}, _ctx(config={"model": "gpt-image-9"}))["available"] is False
    assert OpenAIImagesProvider().run_action("list_models", {}, _ctx(config={"model": "gpt-image-1-mini"}))["available"] is False


def test_generate_sends_quality_format_and_background_for_gpt_image_models():
    http = _StubHttp()
    OpenAIImagesProvider().run_action(
        "generate",
        {"prompt": "a lantern", "quality": "high", "output_format": "jpeg"},
        _ctx(config={"model": "gpt-image-2", "quality": "low"}, http=http),
    )
    assert http.last["json"]["quality"] == "high" and http.last["json"]["output_format"] == "jpeg" and "background" not in http.last["json"]
    http = _StubHttp()
    OpenAIImagesProvider().run_action(
        "generate",
        {"prompt": "a lantern", "background": "transparent"},
        _ctx(config={"model": _FLARE, "output_format": "webp"}, http=http),
    )
    assert (http.last["json"]["quality"], http.last["json"]["output_format"], http.last["json"]["background"]) == ("auto", "webp", "transparent")
    with pytest.raises(ValueError, match="transparent background needs png or webp"):
        OpenAIImagesProvider().run_action(
            "generate", {"prompt": "x", "background": "transparent", "output_format": "jpeg"}, _ctx(config={"model": "gpt-image-2"})
        )
    with pytest.raises(ValueError, match="quality must be one of"):
        OpenAIImagesProvider().run_action("generate", {"prompt": "x", "quality": "ultra"}, _ctx(config={"model": "gpt-image-2"}))


def test_the_guide_ships_and_names_the_models():
    from marvin_integration_sdk import load_guide

    guide = load_guide(OpenAIImagesProvider)
    assert guide.startswith("# OpenAI Images") and _SUNBURST in guide and _FLARE in guide and "List image models" in guide
    assert "2027-02-10" in guide  # when gpt-image-2 stops


def test_generate_returns_canonical_output():
    http = _StubHttp(payload={"data": [{"b64_json": _FAKE_B64}], "usage": {"input_tokens": 10, "output_tokens": 100}})
    out = OpenAIImagesProvider().run_action("generate", {"prompt": "a rustic workshop", "count": 1}, _ctx(http=http))
    assert out["images"] == [{"image_b64": _FAKE_B64}]
    # usage surfaced for core cost logging
    assert out["usage"]["provider_type"] == "openai"
    assert out["usage"]["input_tokens"] == 10 and out["usage"]["output_tokens"] == 100
    # canonical inputs → OpenAI request shape; generous timeout for slow generation
    assert http.last["json"]["prompt"] == "a rustic workshop"
    assert http.last["json"]["n"] == 1
    assert http.last["headers"]["Authorization"].startswith("Bearer ")
    assert http.last["timeout"] == 120


def test_generate_requires_prompt():
    with pytest.raises(ValueError):
        OpenAIImagesProvider().run_action("generate", {}, _ctx())


def test_http_error_surfaces():
    http = _StubHttp(status=401, payload={"error": {"message": "bad key"}})
    with pytest.raises(ValueError):
        OpenAIImagesProvider().run_action("generate", {"prompt": "x"}, _ctx(http=http))


# ── edit ──────────────────────────────────────────────────────────────────────
_PICTURE = b"\x89PNG-the-product-photo"


def _edit(http, **args):
    base = {"prompt": "Remove the background", "image_b64": base64.b64encode(_PICTURE).decode(), "image_mime": "image/png"}
    return OpenAIImagesProvider().run_action("edit", {**base, **args}, _ctx(http=http))


def test_edit_is_an_image_edit_capability_that_needs_approval():
    action = next(a for a in OpenAIImagesProvider().actions if a.key == "edit")
    assert action.capability == "image.edit" and action.requires_approval is True and action.cost_hint == "paid"
    assert action.input_schema["required"] == ["prompt"]


def test_edit_sends_the_picture_as_a_file_and_returns_one_image():
    http = _StubHttp(payload={"data": [{"b64_json": _FAKE_B64}], "usage": {"input_tokens": 5, "output_tokens": 50}})

    out = _edit(http, background="transparent")

    assert out["image_b64"] == _FAKE_B64 and out["usage"]["output_tokens"] == 50
    assert http.last["url"].endswith("/v1/images/edits") and http.last["json"] is None
    content_type = http.last["headers"]["Content-Type"]
    assert content_type.startswith("multipart/form-data; boundary=")
    body = http.last["data"]
    assert _PICTURE in body and b'name="image"; filename="image-1.png"' in body
    for field, value in (
        ("prompt", b"Remove the background"),
        ("background", b"transparent"),
        ("output_format", b"png"),
    ):
        assert f'name="{field}"\r\n\r\n'.encode() + value in body, field
    assert b'name="input_fidelity"' not in body  # not documented for the default model


@pytest.mark.parametrize("model", [_SUNBURST, _FLARE, "gpt-image-2"])
def test_a_steps_fidelity_is_accepted_but_not_sent(model):
    http = _StubHttp()
    out = OpenAIImagesProvider().run_action(
        "edit", {"prompt": "x", "image_b64": _FAKE_B64, "fidelity": "high"}, _ctx(config={"model": model}, http=http)
    )
    assert out["image_b64"] == _FAKE_B64 and b'name="input_fidelity"' not in http.last["data"]


def _picture_b64(tag: bytes) -> str:
    return base64.b64encode(_PICTURE + tag).decode()


def test_references_alone_are_sent_as_several_image_parts():
    http = _StubHttp()
    refs = [
        {"image_b64": _picture_b64(b"cook"), "image_mime": "image/png", "name": "cook"},
        {"image_b64": _picture_b64(b"captain"), "image_mime": "image/webp"},
    ]

    out = OpenAIImagesProvider().run_action("edit", {"prompt": "The two argue", "reference_images": refs}, _ctx(http=http))

    body = http.last["data"]
    assert out["image_b64"] == _FAKE_B64 and body.count(b'name="image[]"') == 2 and b'name="image"' not in body
    assert body.index(_PICTURE + b"cook") < body.index(_PICTURE + b"captain")  # in the order given
    assert b'filename="image-2.webp"' in body and b"Content-Type: image/webp" in body


def test_the_source_goes_first_then_the_references():
    http = _StubHttp()
    OpenAIImagesProvider().run_action(
        "edit",
        {"prompt": "x", "image_b64": _picture_b64(b"deck"), "reference_images": [{"image_b64": _picture_b64(b"cook")}]},
        _ctx(http=http),
    )
    body = http.last["data"]
    assert body.count(b'name="image[]"') == 2 and body.index(_PICTURE + b"deck") < body.index(_PICTURE + b"cook")


def test_more_than_sixteen_pictures_or_bad_base64_is_refused_before_any_request():
    http = _StubHttp()
    refs = [{"image_b64": _picture_b64(b"x")}] * 16
    with pytest.raises(ValueError, match="up to 16 pictures; this has 17"):
        OpenAIImagesProvider().run_action("edit", {"prompt": "x", "image_b64": _picture_b64(b"y"), "reference_images": refs}, _ctx(http=http))
    with pytest.raises(ValueError, match="isn't valid base64"):
        OpenAIImagesProvider().run_action("edit", {"prompt": "x", "reference_images": [{"image_b64": "!!!"}]}, _ctx(http=http))
    assert http.last is None


def test_edit_without_a_picture_or_with_an_error_says_so():
    with pytest.raises(ValueError, match="source or references"):
        _edit(_StubHttp(), image_b64="")
    with pytest.raises(ValueError, match="HTTP 400"):
        _edit(_StubHttp(status=400, payload={"error": {"message": "bad"}}))


def test_a_steps_own_size_wins_over_the_connections_for_generate_and_edit_and_a_bad_one_is_refused():
    http = _StubHttp()
    OpenAIImagesProvider().run_action(
        "generate", {"prompt": "a lantern", "size": "1536x1024"}, _ctx(config={"model": "gpt-image-2", "size": "1024x1536"}, http=http)
    )
    assert http.last["json"]["size"] == "1536x1024"  # this step's, not the connection's portrait
    http = _StubHttp()
    OpenAIImagesProvider().run_action("generate", {"prompt": "a lantern"}, _ctx(config={"model": "gpt-image-2", "size": "1024x1536"}, http=http))
    assert http.last["json"]["size"] == "1024x1536"  # no size on the step: the connection's
    http = _StubHttp()
    OpenAIImagesProvider().run_action("generate", {"prompt": "x", "size": "AUTO"}, _ctx(config={"model": "gpt-image-2"}, http=http))
    assert http.last["json"]["size"] == "auto"
    with pytest.raises(ValueError, match="size must be like 1536x1024"):
        OpenAIImagesProvider().run_action("generate", {"prompt": "x", "size": "huge"}, _ctx(config={"model": "gpt-image-2"}))


def _edit_with(args, config, http):
    return OpenAIImagesProvider().run_action("edit", {"prompt": "add snow", "image_b64": _FAKE_B64, **args}, _ctx(config=config, http=http))


def _field(http, field):
    marker = f'name="{field}"\r\n\r\n'.encode()
    body = http.last["data"]
    return body.split(marker, 1)[1].split(b"\r\n", 1)[0].decode() if marker in body else None


def test_edit_takes_the_connections_quality_and_format_and_a_step_may_override_them():
    config = {"model": "gpt-image-2", "quality": "low", "output_format": "webp"}
    http = _StubHttp()
    _edit_with({}, config, http)
    assert (_field(http, "quality"), _field(http, "output_format"), _field(http, "background")) == ("low", "webp", None)
    http = _StubHttp()
    _edit_with({"quality": "high", "output_format": "jpeg"}, config, http)
    assert (_field(http, "quality"), _field(http, "output_format")) == ("high", "jpeg")


def test_edit_keeps_a_transparent_background_in_png_unless_the_step_says_otherwise():
    config = {"model": _FLARE, "output_format": "jpeg"}
    http = _StubHttp()
    _edit_with({"background": "transparent"}, config, http)
    assert (_field(http, "output_format"), _field(http, "background")) == ("png", "transparent")
    with pytest.raises(ValueError, match="transparent background needs png or webp"):
        _edit_with({"background": "transparent", "output_format": "jpeg"}, config, _StubHttp())
    with pytest.raises(ValueError, match="quality must be one of"):
        _edit_with({"quality": "ultra"}, config, _StubHttp())


def test_edit_declares_the_quality_and_format_a_step_may_set():
    edit = next(a for a in OpenAIImagesProvider.actions if a.key == "edit")
    assert {"quality", "output_format", "background"} <= set(edit.input_schema["properties"])


# ── models ────────────────────────────────────────────────────────────────────
def test_a_connection_with_no_model_uses_sunburst_for_generate_and_edit():
    assert OpenAIImagesProvider.config_schema["properties"]["model"]["default"] == _SUNBURST
    http = _StubHttp()
    out = OpenAIImagesProvider().run_action("generate", {"prompt": "x"}, _ctx(http=http))
    assert http.last["json"]["model"] == _SUNBURST and out["usage"]["model"] == _SUNBURST
    http = _StubHttp()
    _edit(http)
    assert f'name="model"\r\n\r\n{_SUNBURST}'.encode() in http.last["data"]


@pytest.mark.parametrize(
    ("model", "shutdown"),
    [
        ("gpt-image-1", "2026-10-23"),
        ("gpt-image-1-mini", "2026-12-01"),
        ("gpt-image-1.5", "2026-12-01"),
        ("gpt-image-1.5-2025-12-16", "2026-12-01"),
        ("chatgpt-image-latest", "2026-12-01"),
    ],
)
def test_a_shut_down_model_is_refused_with_what_to_do_and_nothing_is_sent(model, shutdown):
    http = _StubHttp()
    ctx = _ctx(config={"model": model}, http=http)
    p = OpenAIImagesProvider()
    for key, args in (("generate", {"prompt": "x"}), ("edit", {"prompt": "x", "image_b64": _FAKE_B64})):
        with pytest.raises(ValueError) as refused:
            p.run_action(key, args, ctx)
        why = str(refused.value)
        assert model in why and shutdown in why and _SUNBURST in why and _FLARE in why and "billed differently" in why
    status, told = p.check(ctx)
    assert status == "error" and told == why
    assert http.last is None and http.last_get is None


@pytest.mark.parametrize("model", ["gpt-image-2", "gpt-image-2-2026-04-21"])
def test_gpt_image_2_works_until_the_day_it_shuts_down(model, today):
    today(date(2027, 2, 9))
    http = _StubHttp()
    OpenAIImagesProvider().run_action("generate", {"prompt": "x"}, _ctx(config={"model": model}, http=http))
    assert http.last["json"]["model"] == model
    today(date(2027, 2, 10))
    http = _StubHttp()
    with pytest.raises(ValueError, match="2027-02-10"):
        OpenAIImagesProvider().run_action("generate", {"prompt": "x"}, _ctx(config={"model": model}, http=http))
    assert http.last is None


@pytest.mark.parametrize("quality", ["xhigh", "max"])
@pytest.mark.parametrize("model", [_SUNBURST, _FLARE])
def test_the_2_6_models_take_the_two_higher_qualities(model, quality):
    http = _StubHttp()
    OpenAIImagesProvider().run_action("generate", {"prompt": "x", "quality": quality}, _ctx(config={"model": model}, http=http))
    assert http.last["json"]["quality"] == quality
    http = _StubHttp()
    _edit_with({}, {"model": model, "quality": quality}, http)
    assert _field(http, "quality") == quality


@pytest.mark.parametrize("quality", ["xhigh", "max"])
def test_gpt_image_2_refuses_the_higher_qualities_before_any_request(quality):
    http = _StubHttp()
    with pytest.raises(ValueError, match="takes quality auto, low, medium or high"):
        OpenAIImagesProvider().run_action("generate", {"prompt": "x", "quality": quality}, _ctx(config={"model": "gpt-image-2"}, http=http))
    with pytest.raises(ValueError, match="takes quality auto, low, medium or high"):
        _edit_with({}, {"model": "gpt-image-2", "quality": quality}, http)
    assert http.last is None
