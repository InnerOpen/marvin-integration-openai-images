"""OpenAI images — a capability provider advertising `image.generate` and `image.edit`.

* ``generate`` — in ``{prompt, count?}`` → out ``{images: [{image_b64}]}``.
* ``edit`` — in ``{prompt, image_b64?, image_mime?, reference_images?, background?, fidelity?}`` → out ``{image_b64}``: the
  picture changed as the prompt says (its background removed, set in a new scene, a seasonal variant). Marvin fills ``image_b64`` from the workflow step's ``source`` and keeps
  the result as a version of that picture; ``reference_images`` (the step's ``references``: up to 16 pictures in all, e.g.
  a character's master and a style sheet) make a new picture that goes by them all.

Pure with respect to Marvin — it gets the API key + config + http, and returns image bytes; Marvin persists them.
"""

import base64
import re
import uuid
from datetime import UTC, date, datetime
from typing import ClassVar

from marvin_integration_sdk import (
    CATEGORY_CAPABILITY,
    CredentialField,
    IntegrationContext,
    IntegrationProvider,
    ProviderAction,
    register_provider,
)

_ENDPOINT = "https://api.openai.com/v1/images/generations"
_EDIT_ENDPOINT = "https://api.openai.com/v1/images/edits"
_MODELS_ENDPOINT = "https://api.openai.com/v1/models"
_DEFAULT_MODEL = "gpt-image-2.6-sunburst"  # OpenAI: "detailed visual work"
_FAST_MODEL = "gpt-image-2.6-flare"  # OpenAI: "fast iteration"; the same price per token as Sunburst
# OpenAI's shutdown dates (developers.openai.com/api/docs/deprecations, read 2026-12-14). From its date a model is refused, not swapped for a
# replacement: which one to take, and what it then costs, is the connection owner's choice.
_SHUTDOWNS = {
    "gpt-image-1": date(2026, 10, 23),
    "gpt-image-1-mini": date(2026, 12, 1),
    "gpt-image-1.5": date(2026, 12, 1),
    "gpt-image-1.5-2025-12-16": date(2026, 12, 1),
    "chatgpt-image-latest": date(2026, 12, 1),
    "gpt-image-2": date(2027, 2, 10),
    "gpt-image-2-2026-04-21": date(2027, 2, 10),
}
_QUALITIES = ("auto", "low", "medium", "high", "xhigh", "max")
_HIGHER_QUALITIES = ("xhigh", "max")
_NO_HIGHER_QUALITIES = ("gpt-image-2", "gpt-image-2-2026-04-21")
_SIZE = re.compile(r"^\d{3,4}x\d{3,4}$")


def _today() -> date:
    return datetime.now(UTC).date()


def _shut_down(model: str) -> str | None:
    """Why `model` can't be used any more, and what to set instead; None while it still works."""
    gone = _SHUTDOWNS.get(model)
    if gone is None or _today() < gone:
        return None
    return (
        f"OpenAI shut down the model “{model}” on {gone}. Set the connection's model to {_DEFAULT_MODEL} (detailed work) "
        f"or {_FAST_MODEL} (fast iteration). It isn't switched for you: the replacement may be billed differently."
    )


def _size(args: dict, cfg: dict) -> str:
    """The picture's size: the step's own `size` (1536x1024 for a landscape sheet), else the connection's, else square. `auto` lets the model choose."""
    size = str((args or {}).get("size") or cfg.get("size") or "1024x1024").strip().lower()
    if size != "auto" and not _SIZE.match(size):
        raise ValueError("size must be like 1536x1024 (width x height in pixels) or auto")
    return size


_FORMATS = ("png", "jpeg", "webp")


def _options(args: dict, cfg: dict, model: str) -> dict:
    """`quality`, `output_format` and `background` for a generate or edit request: the step's own, else the connection's."""
    quality = args.get("quality") or cfg.get("quality") or "auto"
    fmt = args.get("output_format") or cfg.get("output_format") or "png"
    background = args.get("background") or "auto"
    if quality not in _QUALITIES or fmt not in _FORMATS:
        raise ValueError(f"quality must be one of {', '.join(_QUALITIES)} and output_format one of {', '.join(_FORMATS)}.")
    if quality in _HIGHER_QUALITIES and model in _NO_HIGHER_QUALITIES:
        raise ValueError(f"“{model}” takes quality auto, low, medium or high; xhigh and max need {_DEFAULT_MODEL} or {_FAST_MODEL}.")
    if background == "transparent" and fmt == "jpeg":
        raise ValueError("A transparent background needs png or webp, not jpeg.")
    return {"quality": quality, "output_format": fmt, **({"background": background} if background != "auto" else {})}


_QUALITY_INPUT = {
    "type": "string",
    "title": "Quality",
    "enum": list(_QUALITIES),
    "description": "low is for quick drafts; higher is for finals. xhigh and max are not for gpt-image-2. Default from the connection.",
}
_FORMAT_INPUT = {"type": "string", "title": "Picture format", "enum": list(_FORMATS), "description": "Default from the connection."}
_MAX_EDIT_BYTES = 50 * 1024 * 1024  # the edits API's limit per image
_MAX_EDIT_IMAGES = 16  # …and how many pictures one edit can go by
# Image generation is slow — set a generous timeout (the resolver caps wall-clock on its side).
_TIMEOUT = 120


@register_provider
class OpenAIImagesProvider(IntegrationProvider):
    slug = "openai_images"
    name = "OpenAI Images"
    description = "Generate images from a text prompt, or edit a picture (remove its background, new scenes, variants), via the OpenAI image API."
    category = CATEGORY_CAPABILITY
    icon = "🎨"
    logo = "logo.svg"
    # What Marvin learns about this provider (SDK 0.9.0): models, cost, formats and how a workflow uses it.
    guide = "guide.md"

    credentials = (CredentialField(key="api_key", label="OpenAI API Key", help="An OpenAI API key (sk-…) with image access."),)
    config_schema: ClassVar[dict] = {
        "type": "object",
        "properties": {
            "model": {
                "type": "string",
                "title": "Model",
                "default": _DEFAULT_MODEL,
                "description": f"{_DEFAULT_MODEL} for detailed work, {_FAST_MODEL} for fast drafts (the same price per token). "
                "gpt-image-2 works until 2027-02-10.",
            },
            "size": {
                "type": "string",
                "title": "Size (pixels)",
                "default": "1024x1024",
                "description": "The picture's dimensions: 1024x1024 (square), 1536x1024 (landscape), 1024x1536 (portrait), auto, or another "
                "width x height (multiples of 16, no edge over 3840, at most 3:1, 655,360 to 8,294,400 pixels).",
            },
            "quality": {
                "type": "string",
                "title": "Quality",
                "enum": list(_QUALITIES),
                "default": "auto",
                "description": "The default for every call; a step may override it.",
            },
            "output_format": {
                "type": "string",
                "title": "Picture format",
                "enum": list(_FORMATS),
                "default": "png",
                "description": "jpeg is smaller and what Instagram's feed takes.",
            },
        },
        "additionalProperties": False,
    }
    actions = (
        ProviderAction(
            key="generate",
            label="Generate image",
            description="Generate an image from a text prompt.",
            capability="image.generate",
            input_schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "title": "Prompt"},
                    "count": {"type": "integer", "title": "Count", "default": 1},
                    "size": {
                        "type": "string",
                        "title": "Size (pixels)",
                        "description": "This step's own size, e.g. 1536x1024 (landscape), 1024x1536 (portrait), 1024x1024 or auto; default from the connection.",
                    },
                    "quality": _QUALITY_INPUT,
                    "output_format": _FORMAT_INPUT,
                    "background": {
                        "type": "string",
                        "title": "Background",
                        "enum": ["auto", "transparent", "opaque"],
                        "description": "transparent needs png or webp.",
                    },
                    "reference_image_b64": {"type": "string", "title": "Reference image (ignored for generation)"},
                },
                "required": ["prompt"],
            },
            output_schema={
                "type": "object",
                "properties": {"images": {"type": "array", "items": {"type": "object", "properties": {"image_b64": {"type": "string"}}}}},
            },
            cost_hint="paid",
            requires_approval=True,
        ),
        ProviderAction(
            key="edit",
            label="Edit an image",
            description="Change a picture as the prompt says — remove its background, set it in a new scene, make a seasonal "
            "variant — keeping its details. The workflow step's source is the picture. With `references` (up to 16 more "
            "pictures: a character's master, a style sheet) it makes a new picture that goes by them all, with or without a source.",
            capability="image.edit",
            input_schema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "title": "What to change"},
                    "size": {
                        "type": "string",
                        "title": "Size (pixels)",
                        "description": "This step's own size, e.g. 1536x1024 (landscape), 1024x1536 (portrait), 1024x1024 or auto; default from the connection.",
                    },
                    "quality": _QUALITY_INPUT,
                    "output_format": _FORMAT_INPUT,
                    "image_b64": {"type": "string", "title": "The picture (filled in from the step's source)"},
                    "image_mime": {"type": "string", "title": "Its type", "default": "image/png"},
                    "reference_images": {
                        "type": "array",
                        "title": "More pictures to go by (filled in from the step's references)",
                        "items": {
                            "type": "object",
                            "properties": {"image_b64": {"type": "string"}, "image_mime": {"type": "string"}, "name": {"type": "string"}},
                        },
                    },
                    "background": {"type": "string", "title": "Background", "enum": ["auto", "transparent", "opaque"], "default": "auto"},
                    "fidelity": {
                        "type": "string",
                        "title": "Keep the details",
                        "enum": ["high", "low"],
                        "description": "No current model takes this; it is accepted so that steps which set it still run.",
                    },
                },
                "required": ["prompt"],
            },
            output_schema={"type": "object", "properties": {"image_b64": {"type": "string"}}},
            cost_hint="paid",
            requires_approval=True,
        ),
        ProviderAction(
            key="list_models",
            label="List image models",
            description="The image models this key can use, and whether the connection's model is one of them — a free way to test the connection.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            output_schema={
                "type": "object",
                "properties": {
                    "models": {"type": "array", "items": {"type": "string"}},
                    "configured": {"type": "string"},
                    "available": {"type": "boolean"},
                },
            },
            cost_hint="free",
        ),
    )

    def check(self, ctx: IntegrationContext) -> tuple[str, str | None]:
        """A real check (free): the key must be accepted and the connection's model must be one it can use."""
        if not ctx.secret:
            return ("unconfigured", "Missing OpenAI API key.")
        if not ctx.secret.startswith("sk-"):
            return ("error", "That doesn't look like an OpenAI API key (should start with sk-).")
        model = self._model(ctx)
        if gone := _shut_down(model):
            return ("error", gone)
        try:
            resp = ctx.http.get(f"{_MODELS_ENDPOINT}/{model}", headers={"Authorization": f"Bearer {ctx.secret}"}, timeout=20)
        except Exception as e:  # noqa: BLE001 — the message is the diagnosis
            return ("error", f"OpenAI didn't answer: {e}")
        if resp.status_code == 401:
            return ("error", "OpenAI rejected the API key.")
        if resp.status_code == 404:
            return ("error", f"This key can't use the model “{model}” — pick one from List image models.")
        if not resp.ok:
            return ("error", f"OpenAI returned HTTP {resp.status_code}: {resp.text[:200]}")
        return ("ok", None)

    @staticmethod
    def _model(ctx: IntegrationContext) -> str:
        return (ctx.config or {}).get("model") or _DEFAULT_MODEL

    def _usable_model(self, ctx: IntegrationContext) -> str:
        """The connection's model for a paid call: a shut-down one is refused here, before anything is sent."""
        model = self._model(ctx)
        if gone := _shut_down(model):
            raise ValueError(gone)
        return model

    def run_action(self, key: str, args: dict, ctx: IntegrationContext) -> dict:
        if key not in ("generate", "edit", "list_models"):
            raise NotImplementedError(f"openai_images has no action '{key}'")
        if not ctx.secret:
            raise ValueError("No OpenAI API key configured.")
        if key == "list_models":
            return self._list_models(ctx)
        if key == "edit":
            return self._edit(args or {}, ctx)
        prompt = (args or {}).get("prompt")
        if not prompt:
            raise ValueError("A 'prompt' is required.")

        cfg = ctx.config or {}
        model = self._usable_model(ctx)
        # No response_format: newer image endpoints reject it, and the gpt-image models return b64_json.
        body = {"model": model, "prompt": prompt, "n": int((args or {}).get("count") or 1), "size": _size(args, cfg)}
        body.update(_options(args or {}, cfg, model))

        payload = self._post(ctx, _ENDPOINT, "request", json=body)
        images = [{"image_b64": item["b64_json"]} for item in payload.get("data", []) if item.get("b64_json")]

        # Surface usage so the core can record the call and its cost (data only — the provider
        # stays DB-free). The images API returns token usage.
        return {"images": images, "usage": _usage(payload, model)}

    @staticmethod
    def _post(ctx: IntegrationContext, url: str, what: str, *, content_type: str = "", **body) -> dict:
        """POST to the images API and give its JSON answer; ``what`` names the request in a failure."""
        headers = {"Authorization": f"Bearer {ctx.secret}", **({"Content-Type": content_type} if content_type else {})}
        try:
            resp = ctx.http.post(url, headers=headers, timeout=_TIMEOUT, **body)
        except Exception as e:  # surface transport/guard failures cleanly
            ctx.logger.warning(f"[openai_images] {what} failed: {e}")
            raise ValueError(f"OpenAI images {what} failed: {e}") from e
        if not resp.ok:
            raise ValueError(f"OpenAI images returned HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json()

    def _list_models(self, ctx: IntegrationContext) -> dict:
        """The image models this key can use — free, and the plain way to see that the key works."""
        resp = ctx.http.get(_MODELS_ENDPOINT, headers={"Authorization": f"Bearer {ctx.secret}"}, timeout=20)
        if not resp.ok:
            raise ValueError(f"OpenAI returned HTTP {resp.status_code}: {resp.text[:200]}")
        ids = sorted(m.get("id") for m in (resp.json().get("data") or []) if isinstance(m, dict) and m.get("id"))
        models = [i for i in ids if "image" in i and not _shut_down(i)]
        configured = self._model(ctx)
        return {"models": models, "configured": configured, "available": configured in models}

    def _edit(self, args: dict, ctx: IntegrationContext) -> dict:
        prompt = args.get("prompt")
        if not prompt:
            raise ValueError("A 'prompt' is required.")
        pictures = _pictures(args)
        if not pictures:
            raise ValueError("No picture to go by: set the workflow step's source or references.")
        cfg = ctx.config or {}
        model = self._usable_model(ctx)
        # A transparent edit comes back as png unless the step itself asks for another format.
        if args.get("background") == "transparent":
            cfg = {**cfg, "output_format": "png"}
        fields = {"model": model, "prompt": prompt, "size": _size(args, cfg), **_options(args, cfg, model)}
        name = "image[]" if len(pictures) > 1 else "image"
        body, content_type = _multipart(
            fields, [(name, f"image-{i}.{mime.split('/')[-1]}", mime, data) for i, (data, mime) in enumerate(pictures, 1)]
        )
        payload = self._post(ctx, _EDIT_ENDPOINT, "edit request", data=body, content_type=content_type)
        first = next(iter(payload.get("data") or []), {})
        if not first.get("b64_json"):
            raise ValueError("OpenAI images returned no picture.")
        return {
            "image_b64": first["b64_json"],
            "usage": _usage(payload, model),
        }


def _usage(payload: dict, model: str) -> dict:
    """The call's token usage, which Marvin records with its cost (the images API reports it)."""
    u = payload.get("usage") or {}
    input_tokens, output_tokens = u.get("input_tokens", 0), u.get("output_tokens", 0)
    return {
        "provider_type": "openai",
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": u.get("total_tokens", input_tokens + output_tokens),
    }


def _pictures(args: dict) -> list[tuple[bytes, str]]:
    """The pictures an edit goes by, as (bytes, mime): the step's source first, then its references. Each must be valid
    base64 and under the API's size limit; at most `_MAX_EDIT_IMAGES` in all."""
    given = []
    if args.get("image_b64"):
        given.append((args["image_b64"], args.get("image_mime")))
    given += [(r.get("image_b64"), r.get("image_mime")) for r in args.get("reference_images") or [] if isinstance(r, dict) and r.get("image_b64")]
    if len(given) > _MAX_EDIT_IMAGES:
        raise ValueError(f"An edit goes by up to {_MAX_EDIT_IMAGES} pictures; this has {len(given)}.")
    out = []
    for raw, mime in given:
        try:
            data = base64.b64decode(raw.split(",", 1)[-1] if raw.startswith("data:") else raw, validate=True)
        except ValueError as e:
            raise ValueError("A picture isn't valid base64.") from e
        if not data:
            raise ValueError("A picture is empty.")
        if len(data) > _MAX_EDIT_BYTES:
            raise ValueError("A picture is over 50 MB, the most the edits API takes.")
        out.append((data, mime or "image/png"))
    return out


def _multipart(fields: dict, files: list[tuple[str, str, str, bytes]]) -> tuple[bytes, str]:
    """A multipart/form-data body (the edits endpoint takes each picture as a file part) and its Content-Type."""
    boundary = f"marvin-{uuid.uuid4().hex}"
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items()]
    for name, filename, mime, data in files:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\nContent-Type: {mime}\r\n\r\n'.encode()
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"
