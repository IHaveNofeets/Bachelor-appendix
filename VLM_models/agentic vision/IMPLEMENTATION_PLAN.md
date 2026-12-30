# Vision MCP Implementation Plan

This plan implements [VISION_MCP_SPEC.md](VISION_MCP_SPEC.md) as an image-only Python MCP server.

## 1. Non-negotiable rules

- Use Python 3.12 or newer.
- Keep all Python packages inside the repository-local `.venv`.
- Use `uv` to create the environment, lock dependencies, and run commands.
- Never install project packages globally or with system `pip`.
- Extensions are omitted from the initial implementation and require a separate future plan.
- Every exposed tool must have pytest coverage before it is considered complete.
- Work in small milestones and commit every verified milestone.
- Do not implement the entire server in one uncommitted pass.
- A milestone may be committed only after its focused tests and the accumulated test suite pass.
- Keep generated images and temporary artifacts out of Git.

## 2. Technology choices

### Core runtime

- Python 3.12+
- Official MCP Python SDK with FastMCP
- Pydantic for tool input and output schemas
- NumPy for image arrays
- Pillow for image decoding, encoding, and metadata
- OpenCV headless for transforms, filters, geometry, contours, and feature operations

### Development

- `uv` for dependency management and `.venv`
- pytest for all tests
- pytest-cov for coverage reporting
- pytest-asyncio for asynchronous MCP calls
- Ruff for linting and formatting
- mypy for static type checking

## 3. Environment setup

The bootstrap milestone should create the project and local environment with commands equivalent to:

```bash
uv init --package
uv venv
uv add mcp pydantic numpy pillow opencv-python-headless
uv add --dev pytest pytest-cov pytest-asyncio ruff mypy
uv sync
```

Run all project commands through `uv run`, for example:

```bash
uv run pytest
uv run ruff check .
uv run mypy src
uv run vision-mcp
```

Add at least these paths to `.gitignore`:

```gitignore
.venv/
__pycache__/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/
dist/
build/
artifacts/
```

Commit the lock file. Do not commit `.venv`, test output images, or runtime artifacts.

## 4. Target structure

```text
.
├── pyproject.toml
├── uv.lock
├── src/vision_mcp/
│   ├── __init__.py
│   ├── server.py
│   ├── config.py
│   ├── schemas.py
│   ├── errors.py
│   ├── artifacts.py
│   ├── image_io.py
│   ├── tools/
│   │   ├── inspection.py
│   │   ├── geometry.py
│   │   ├── enhancement.py
│   │   ├── segmentation.py
│   │   ├── features.py
│   │   ├── text_codes.py
│   │   └── output.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── contract/
│   ├── integration/
│   └── tools/
├── VISION_MCP_SPEC.md
└── IMPLEMENTATION_PLAN.md
```

Tool modules own image operations. `server.py` only registers tools and starts the transport. `artifacts.py` owns immutable image references and lifecycle.

## 5. Test contract for every tool

No MCP tool is complete until its tests cover all applicable items below.

1. The tool is listed by MCP discovery with the expected name and schema.
2. A representative valid input returns the expected result shape.
3. Numeric results or output pixels are checked against a known result with an explicit tolerance.
4. Returned image dimensions, channels, color space, and coordinate metadata are correct.
5. Invalid arguments return the specified stable error code.
6. Missing and expired `image_id` values return `ARTIFACT_NOT_FOUND`.
7. Inputs remain unchanged after image-producing operations.
8. Repeated deterministic calls produce equivalent output.
9. Limits and unsupported formats fail clearly.
10. The tool works through the MCP call boundary, not only as a direct Python function.

Use small generated fixtures for exact tests: solid colors, gradients, checkerboards, geometric shapes, text samples, transformed image pairs, and known masks. Keep a few tiny encoded fixtures for decoder and metadata tests. Avoid large opaque fixture collections.

## 6. Subagent workflow

Use a coordinator agent to own contracts, integration, and final review. Delegate bounded milestones to implementation subagents.

Each subagent assignment must include:

- the exact tool family and files it owns;
- the relevant specification sections;
- the shared schemas and invariants it must preserve;
- the focused test command it must pass;
- a prohibition on changing unrelated modules;
- a requirement to implement tests and production code together;
- a requirement to return a summary, test output, and commit hash.

Run independent families in parallel only after shared schemas and artifact storage are committed. Give each concurrent subagent its own Git branch or worktree. Never let concurrent agents edit the same files.

The coordinator must review and integrate each subagent commit separately. After integration, it runs the full quality gate before making an integration commit. Failed work is fixed in a follow-up commit; verified history must not be replaced by one final bulk commit.

Suggested ownership:

| Subagent | Scope |
| --- | --- |
| Foundation | Packaging, configuration, schemas, errors, artifact store, image I/O |
| Inspection | Loading, metadata, validation, quality, histograms, pixels, comparison |
| Geometry | Resize, crop, pad, rotate, flip, translate, affine, perspective, stack, tiles, patches, color conversion |
| Enhancement | Brightness, gamma, normalization, equalization, blur, sharpen, denoise, morphology, threshold, edges, gradients |
| Regions | Components, contours, lines, circles, region measurements, counting |
| Matching | Keypoints, descriptors, matching, alignment, template search, differences, stitching |
| Output | Redaction, annotations, mask overlays, mask colorization, montage, save, release |
| Conformance | MCP discovery, multi-call chains, concurrency, limits, and end-to-end workflows |

## 7. Milestones and mandatory commits

### Milestone 0: Repository bootstrap

Create packaging, `.venv` workflow, lock file, lint/type/test configuration, package entry point, and one server smoke test.

Quality gate:

```bash
uv run ruff check .
uv run mypy src
uv run pytest
```

Required commit:

```text
chore: bootstrap Python MCP project
```

### Milestone 1: Shared contracts and artifact lifecycle

Implement common schemas, result envelopes, error mapping, configuration limits, immutable image storage, loading, lookup, and release. Define image hashing and session cleanup behavior.

Tests must cover schema validation, immutability, expiry, capacity limits, concurrency, and stable errors.

Required commits:

```text
feat: add common vision schemas and errors
feat: add immutable image artifact store
```

### Milestone 2: MCP foundation and inspection tools

Register tools through FastMCP and implement:

- `vision_load_image`
- `vision_get_image_info`
- `vision_validate_image`
- `vision_measure_quality`
- `vision_histogram`
- `vision_sample_pixels`
- `vision_compare_images`
- `vision_get_capabilities`
- `vision_release_image`

Required commit:

```text
feat: add image inspection tools
```

### Milestone 3: Geometry tools

Implement every tool in specification section 6.2. Preserve transforms and coordinate systems explicitly.

Required commits should remain reviewable; split the family when needed:

```text
feat: add basic image geometry tools
feat: add image warping and tiling tools
```

### Milestone 4: Enhancement tools

Implement the core tools in section 6.3. Treat masks as explicit image artifacts with validated dimensions and channel semantics.

Required commits:

```text
feat: add intensity and filtering tools
feat: add morphology threshold and edge tools
```

### Milestone 5: Regions and measurements

Implement components, contours, line and circle detection, region measurements, and object counting. Verify pixel-coordinate conventions with synthetic shapes.

Required commit:

```text
feat: add region detection and measurement tools
```

### Milestone 6: Features and matching

Implement keypoints, descriptors, feature matching, alignment, template search, image differences, and optional classical stitching. Test known transforms and reject weak alignments clearly.

Required commits:

```text
feat: add feature extraction and matching tools
feat: add image alignment and difference tools
```

### Milestone 7: Annotation and output

Implement code reading where its dependency remains lightweight, redaction, drawing, overlays, mask colorization, montage, and save. Saving must obey configured output path policy.

Required commit:

```text
feat: add annotation and output tools
```

### Milestone 8: Core conformance

Add end-to-end MCP tests for:

- discovery of every implemented tool;
- a same-session multi-call pipeline;
- parallel independent calls;
- immutable intermediate images;
- coordinate preservation through chained transforms;
- the color-object counting reference workflow;
- cancellation, size limits, and error propagation where supported.

Required commit:

```text
test: add core MCP conformance suite
```

Tag the first usable core release only after this milestone passes.

### Milestone 9: Release hardening

Add documentation, configuration examples, security checks, performance benchmarks, package build tests, and a clean-environment installation test.

Required commit:

```text
chore: prepare vision MCP release
```

## 8. Commit and integration policy

Before every commit, run the focused tests for the changed tool family. Then run:

```bash
uv run ruff check .
uv run mypy src
uv run pytest
```

A commit must contain one coherent change, its tests, and any necessary documentation. Do not commit known failing tests. Do not squash the full implementation into a single commit. Preserve milestone commits so regressions can be bisected.

Before integrating a subagent branch:

1. Review the diff for scope and shared-contract changes.
2. Run its focused tests.
3. Integrate the commit without mixing unrelated work.
4. Run the complete quality gate.
5. Record fixes in a separate commit when the original commit has already been shared.

Recommended commit prefixes are `chore:`, `feat:`, `fix:`, `test:`, `docs:`, and `refactor:`.

## 9. Completion criteria

The core implementation is complete only when:

- every core tool in the specification is exposed through MCP;
- every exposed tool satisfies the test contract;
- all reference workflows pass as integration tests;
- the server operates from a fresh `uv sync` without global Python packages;
- Ruff, mypy, and the complete pytest suite pass;
- the implementation exists as a sequence of reviewed, working commits.
