# Vision MCP

An image-only MCP toolbox that augments an agent's own visual reasoning with
precise image computation, measurements, transformations, and inspectable
artifacts.

## Development

This project keeps all dependencies in the repository-local `.venv` managed by
`uv`:

```bash
uv sync
uv run pytest
uv run ruff check .
uv run mypy src
```

Run the stdio server with:

```bash
uv run vision-mcp
```

## Agent workflow

For a new image task, agents should call `vision_list_recipes` first. If a
matching recipe exists, `vision_run_recipe` runs it with new image inputs and
optional parameter overrides.

When no recipe fits, the agent can explore with individual tools. Once the
sequence is known, it sends that sequence once to `vision_run_pipeline` and
uses the returned `run_id` for tuning:

```text
vision_run_pipeline(steps, inputs, parameters, return_mode="all")
vision_run_pipeline(from_run=run_id, params={...})
vision_run_pipeline(from_run=run_id, inputs={...})
vision_save_recipe(from_run=run_id, name="...", description="...")
```

Pipeline references use structured values such as `{"$input": "image"}`,
`{"$ref": "steps.mask.images.0"}`, and `{"$param": "threshold"}`. A
pipeline validates its references and tool arguments before executing. Use
`return_mode="all"` while tuning and test a successful run on another sample
before saving it.

## Recipes

Recipes are ordinary JSON files in `<cwd>/.recipes` by default. The server
reads, validates, lists, runs, and saves them through MCP; it never deletes
them. Users can remove recipe files from the workspace directly. Set
`VISION_RECIPE_DIR` to use another folder inside an allowed output root, or
set `VISION_RECIPE_READONLY=1` to disable recipe saving.

Recipes are client- and model-independent data. They contain tool names,
arguments, references, parameter defaults, descriptions, and output mappings;
they contain no image bytes and no executable code.

The implementation is core-only. Model extensions are intentionally deferred.
