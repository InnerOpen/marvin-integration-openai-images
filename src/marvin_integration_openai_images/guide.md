# OpenAI Images

Makes pictures from a prompt, or changes a picture you have, through OpenAI's image API. Every generation and edit
is a paid call, so both actions need a person's approval: in a workflow they run right after an approved **Approval**
step; from the bubble or Ask they wait for the user's yes.

## Connect it

- **API key**: an OpenAI key (`sk-…`) whose project has image access.
- **Model**: `gpt-image-2.6-sunburst` (the default) for detailed work and finals, `gpt-image-2.6-flare` for fast
  drafts and variants. `gpt-image-2` works until OpenAI shuts it down on 2027-02-10.
- **Shut-down models**: a connection still set to `gpt-image-1`, `gpt-image-1-mini`, `gpt-image-1.5` or
  `chatgpt-image-latest` is refused, with nothing sent to OpenAI. Set its model to one of the two above; the plugin
  does not pick one for you, because the replacement may be billed differently.
- **Size**: `1024x1024` (square), `1536x1024` (landscape), `1024x1536` (portrait), `auto`, or another
  `WIDTHxHEIGHT` (both multiples of 16, no edge over 3840, at most 3:1, 655,360 to 8,294,400 pixels).
- **Quality** (`auto`, `low`, `medium`, `high`, `xhigh`, `max`; `gpt-image-2` stops at `high`) and **Picture format**
  (`png`, `jpeg`, `webp`) are the connection's defaults; a step may override them per call.
- **Check connection** really checks: the key is tried and the model must be one the key can use.

## Cost

Billed by OpenAI per token. Standard rates per million tokens, the same for Sunburst, Flare and `gpt-image-2`
(OpenAI's pricing page, 2026-12-14):

| Tokens | Price |
| --- | --- |
| Picture out | $30 |
| Pictures in (the source and references of an edit) | $8 |
| Prompt text in | $5 |

How many tokens one picture takes depends on the model, quality and size, so equal rates don't mean equal cost per
picture: read it from the usage that comes back on every call, which Marvin records in AI executions. These calls are
not part of the workspace's monthly AI total or its limits. `low` quality is for quick drafts; for the one you keep, a higher setting trades cost and time for detail.

## Actions

- **Generate image** (`generate`): `prompt` (required), `count` (default 1), and optionally `size` (this step's own, e.g. `1536x1024` for a
  landscape picture; the connection's size is the default), `quality`,
  `output_format`, `background` (`transparent` needs png or webp). Returns `images: [{image_b64}]` plus `usage`.
  In a workflow Marvin keeps each picture as an asset (prompt, model and run recorded) and the step's output carries
  the asset's id and url; `attach_as` links it to the run's entry in that role.
- **Edit an image** (`edit`): `prompt`, the picture (filled in from the step's `source`), `size`, `quality` and `output_format` (as for `generate`), `background`
  (`auto` / `transparent` / `opaque`). Removes a background, sets the thing in
  a new scene, makes a seasonal variant. Returns one `image_b64`, kept as a version of the source.
  **Keeping a character's look:** give the step `references: [<asset>, …]` (up to 16 pictures in all, with or without a
  `source`) and the picture is made going by all of them: a character's master, a second character, a style sheet. The
  prompt should say what each one is ("the first picture is the cook; keep his face and coat"). The `fidelity` input
  is still accepted but not sent: no current model takes it.
- **List image models** (`list_models`): free. The image models this key can use (shut-down ones left out), the connection's model, and
  whether it is one of them — the plain way to test the connection.

## In workflows

- Always an **Approval** step first; the step after it runs only once approved.
- A picture for Instagram: `output_format: jpeg` on the generate step saves a convert step (the feed takes JPEG only).
- Quick drafts: a connection on `gpt-image-2.6-flare` with quality `low`, named for it, and the recipe's
  `image_integration` variable pointing at it; finals on a `gpt-image-2.6-sunburst` connection.
- Prompts: say what the picture is for and the style; the entry's title and summary are the usual ingredients
  (`${entry.title}`, `${entry.summary}`).

## What it can't do

- Upscale, or make a video.
- Generate without approval.
- Return a picture outside the size limits above; resize or crop with Marvin's `media` step afterwards.
