# Vision MCP Toolbox Specification

**Status:** Draft v0.1  
**Scope:** Raster images only  
**Purpose:** Augment an agent's own visual perception with precise, composable image operations that it can discover and combine to solve many image assignments.

## 1. Design goals

The server MUST:

- expose small, single-purpose image tools rather than assignment-specific workflows;
- complement the agent's visual reasoning with precise computation, measurement, and image manipulation;
- let the agent discover tools through the normal MCP `tools/list` operation;
- allow several dependent or independent tool calls in one assistant turn;
- use stable JSON schemas and opaque image references so outputs can feed later calls;
- return structured measurements, detections, and metadata as well as generated images;
- make deterministic, classical operations available without a model when practical;
- report optional model-backed capabilities instead of hiding unavailable dependencies.

The server MUST NOT:

- contain tools such as `solve_homework`, `answer_assignment`, or other task-specific routers;
- replace the agent's interpretation with general image captioning, visual question answering, or broad semantic classification;
- require a single monolithic pipeline call;
- accept video, audio, 3D data, PDFs, or arbitrary executable code;
- silently resize, rotate, recolor, or otherwise mutate an input image.

Text returned by OCR is structured output from an image operation. It is not an additional input modality.

The governing principle is: **the agent interprets; the MCP computes, measures, transforms, and exposes inspectable evidence.**

## 2. MCP surface

The implementation uses standard MCP tools over the transport selected by the host, such as stdio or Streamable HTTP.

### Required MCP features

- `tools/list` for discovery;
- MCP tool calls with JSON input schemas;
- structured tool results;
- resource links for generated images when the client supports them.
- recipe resources for validated JSON workflows when the client supports them.

### Optional MCP features

- progress notifications for model-backed or long-running operations;
- cancellation;
- logging for debugging;
- an image resource URI scheme such as `vision://image/{image_id}`.

The server does not need custom prompts, sampling, visual reasoning, or a task planner. The agent is the observer and planner.

## 3. Agent interaction model

Each tool performs one operation. A tool call is either independent or consumes an `image_id` produced by an earlier call.

A typical same-turn chain is:

```text
vision_load_image
  -> vision_get_image_info and vision_measure_quality
  -> vision_resize or vision_crop
  -> vision_threshold or vision_detect_objects
  -> vision_connected_components or vision_measure_regions
  -> vision_draw_annotations
  -> vision_save_image
```

Independent calls may be made in parallel. Dependent calls must wait for the referenced artifact. The server MUST support concurrent calls safely and MUST NOT use an implicit global "current image".

Every generated image is immutable. A transforming tool creates a new image artifact and leaves its inputs unchanged. This makes a tool chain explicit, reproducible, and easy for an agent to inspect.

The intended interaction loop is:

```text
agent observes image
  -> forms a hypothesis
  -> calls a tool for precise evidence or manipulation
  -> inspects the returned image and data
  -> revises its hypothesis or calls another tool
  -> produces the final interpretation
```

### 3.1 Recipe-first pipeline workflow

The server SHOULD guide agents through this general workflow:

```text
vision_list_recipes
  -> vision_run_recipe when a suitable recipe exists
  -> individual tools when exploration is needed
  -> vision_run_pipeline once the tool sequence is known
  -> vision_run_pipeline(from_run=..., params=...) while tuning
  -> vision_run_pipeline(from_run=..., inputs=...) on another sample
  -> vision_save_recipe(from_run=...) after validation
```

`vision_run_pipeline` executes existing registered tools in order. It is not a
task router and does not add image-processing behavior. A pipeline run returns
a bounded in-memory `run_id`, allowing the same definition to be rerun with
new inputs or parameter overrides without resending the steps. Run definitions
are lost when the server process exits.

Pipeline steps have the shape `{ "id": "...", "tool": "...", "args": {} }`.
Structured references replace a complete argument value:

```json
{ "$input": "image" }
{ "$ref": "steps.mask.images.0" }
{ "$ref": "steps.measure.data.regions" }
{ "$param": "minimum_area" }
```

References may point only to earlier steps. Pipeline and recipe-management
tools, capability reporting, tool discovery, and early artifact release cannot
be pipeline steps. The pipeline validates tool names, references, parameter
types and ranges, and the selected tool's argument schema before execution.
`dry_run` performs these checks without executing image operations.

`return_mode="all"` returns every completed step result for tuning;
`return_mode="outputs"` returns only the named output references. Generated
intermediate image artifacts may be released after a successful run when they
are not selected outputs.

Recipes are JSON files, not executable code. The default directory is
`<cwd>/.recipes`; `VISION_RECIPE_DIR` may select another directory inside an
allowed output root. `vision_list_recipes`, `vision_get_recipe`,
`vision_run_recipe`, and the `vision://recipe/{name}` resource read recipes;
`vision_save_recipe` writes them. There is no recipe deletion tool: users
remove files from the workspace. `VISION_RECIPE_READONLY=1` disables saving.

## 4. Common data model

### 4.1 Image input

Every image-taking tool accepts an `image` field. Multi-image tools accept `images`.

An image input is one of:

```json
{ "image_id": "img_01H..." }
```

```json
{ "uri": "file:///allowed/input/photo.png" }
```

```json
{
  "base64": "...",
  "mime_type": "image/png"
}
```

`image_id` is preferred after the first call. The server MAY accept an MCP image content item as an equivalent input when the client provides one.

`vision_load_image` is the explicit ingestion and validation tool. Other tools MAY ingest a URI or base64 input directly, but they MUST return a normal `image_id` for every generated image.

### 4.2 Image reference

A returned image reference has this minimum shape:

```json
{
  "image_id": "img_01H...",
  "mime_type": "image/png",
  "width": 1920,
  "height": 1080,
  "channels": 3,
  "color_space": "srgb",
  "has_alpha": false
}
```

Additional metadata MAY include bit depth, file size, source hash, and a resource URI. `image_id` values are opaque and MUST NOT be treated as filesystem paths.

The server MUST retain referenced artifacts for at least the active MCP session, or return a clear `LIMIT_EXCEEDED` error before evicting one. An optional `vision_release_image` tool may release artifacts early.

### 4.3 Common options

Tools use a tool-specific `options` object. Common options, when relevant, are:

```json
{
  "output": {
    "format": "png",
    "quality": 90,
    "max_width": 2048,
    "max_height": 2048,
    "include_preview": true
  }
}
```

The server MUST document defaults in each tool schema. It MUST NOT silently apply a lossy format or a size limit that changes the requested result; any applied limit belongs in `warnings` and `provenance`.

### 4.4 Coordinates and geometry

- Pixel coordinates use origin `(0, 0)` at the top-left.
- `x` increases to the right and `y` increases downward.
- A box is `{ "x": 10, "y": 20, "width": 80, "height": 40 }`.
- A point is `{ "x": 10, "y": 20 }`.
- A polygon is an array of points in image pixel coordinates.
- Pixel coordinates are the default. Normalized coordinates in `[0, 1]` may be requested explicitly.
- A box uses half-open bounds: `[x, x + width)` and `[y, y + height)`.
- Masks have the same width and height as their source unless the result explicitly reports a different coordinate transform.

Tools that change geometry MUST return the transform or the new image dimensions. Tools MUST NOT return coordinates in a different coordinate system without naming it.

### 4.5 Tool result envelope

Successful calls return structured content with this logical shape:

```json
{
  "ok": true,
  "images": [],
  "data": {},
  "warnings": [],
  "provenance": {
    "tool": "vision_get_image_info",
    "tool_version": "0.1.0",
    "inputs": ["img_01H..."],
    "deterministic": true
  }
}
```

- `images` contains zero or more `ImageRef` objects.
- `data` contains the operation-specific result.
- `warnings` contains non-fatal issues in plain language and machine-readable form when useful.
- `provenance` records the tool, version, input ids, and relevant model or parameter information.

The MCP content array SHOULD contain a short human-readable summary plus resource links or image content for returned images. Large images and large arrays SHOULD be referenced rather than duplicated as base64 in text.

### 4.6 Errors

Tool failures MUST use MCP's error indication and a stable application error code:

```json
{
  "ok": false,
  "error": {
    "code": "INVALID_IMAGE",
    "message": "The image could not be decoded as PNG or JPEG.",
    "retryable": false,
    "details": {}
  }
}
```

Recommended codes:

`INVALID_ARGUMENT`, `INVALID_IMAGE`, `UNSUPPORTED_FORMAT`, `ARTIFACT_NOT_FOUND`, `LIMIT_EXCEEDED`, `PERMISSION_DENIED`, `MODEL_UNAVAILABLE`, `DEPENDENCY_UNAVAILABLE`, `TIMEOUT`, and `INTERNAL_ERROR`.

Malformed MCP requests may use normal protocol errors. Operation-specific failures should use the envelope above so an agent can reason about them.

## 5. Discovery and capability reporting

The normal MCP `tools/list` response is the canonical discovery mechanism. Every tool description SHOULD state:

- what visual problem it solves;
- accepted image inputs;
- whether it returns an image, structured data, or both;
- whether it is deterministic or model-backed;
- important cost, size, and dependency constraints;
- one short example of when an agent should choose it.

Tool names use lowercase snake case and the `vision_` prefix:

```text
vision_<category>_<operation>
```

The optional `vision_get_capabilities` tool returns runtime information that is difficult to express in a static tool description:

```json
{
  "server_version": "0.1.0",
  "formats": ["image/png", "image/jpeg", "image/webp", "image/tiff"],
  "limits": {
    "max_pixels": 25000000,
    "max_input_bytes": 50000000
  },
  "tools": [
    {
      "name": "vision_detect_objects",
      "available": true,
      "mode": "model",
      "models": ["default"]
    }
  ]
}
```

A tool that depends on an unavailable model MUST remain discoverable with `available: false` or an equivalent description. The agent can then choose a classical alternative or explain the limitation.

## 6. Tool library

The following library is the intended broad baseline. Tools marked **core** should work without a machine-learning model. Tools marked **extension** may use a model, but must return precise spatial or numeric artifacts that augment the agent's own vision. Tools marked **optional** extend the baseline but use the same schemas and naming rules.

General captioning, visual question answering, and broad image classification are intentionally excluded because the agent should perform that interpretation itself.

### 6.1 Input and inspection

| Tool | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_load_image` | core | Decode, validate, and register an image input. | Image reference and metadata |
| `vision_get_image_info` | core | Read dimensions, channels, color space, alpha, format, and size. | Metadata |
| `vision_validate_image` | core | Check decodability, dimensions, channel values, and common corruption. | Validation report |
| `vision_measure_quality` | core | Measure blur, noise, exposure, contrast, saturation, and clipping. | Quality metrics |
| `vision_histogram` | core | Compute per-channel or luminance histograms. | Bins, counts, ranges, summary |
| `vision_sample_pixels` | core | Read pixels at points or in a region. | Pixel values and coordinates |
| `vision_compare_images` | core | Compare dimensions, pixels, colors, or perceptual similarity. | Metrics and optional diff image |
| `vision_get_capabilities` | core | Report formats, limits, and runtime model availability. | Capability report |

### 6.2 Geometry and image transforms

| Tool | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_resize` | core | Resize with a named interpolation method. | Image |
| `vision_crop` | core | Extract a box or polygon region. | Image and crop transform |
| `vision_pad` | core | Add borders with a color, reflection, or constant value. | Image |
| `vision_rotate` | core | Rotate by an angle with an explicit expansion policy. | Image and transform |
| `vision_flip` | core | Flip horizontally or vertically. | Image |
| `vision_translate` | core | Shift an image by pixel offsets. | Image and transform |
| `vision_affine_transform` | core | Apply a 2D affine matrix. | Image and transform |
| `vision_perspective_warp` | core | Apply a four-point or homography warp. | Image and transform |
| `vision_stack_images` | core | Concatenate images horizontally, vertically, or in a grid. | Image and placement metadata |
| `vision_tile_image` | core | Split an image into fixed-size tiles with overlap. | Images and tile boxes |
| `vision_extract_patches` | core | Extract patches at explicit points or a sliding window. | Images and patch metadata |
| `vision_convert_color` | core | Convert RGB, RGBA, grayscale, HSV, HSL, Lab, or YCrCb. | Image |

### 6.3 Enhancement and filtering

| Tool | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_brightness_contrast` | core | Adjust brightness, contrast, and optional saturation. | Image |
| `vision_gamma` | core | Apply gamma correction. | Image |
| `vision_normalize` | core | Normalize intensity globally or per channel. | Image and parameters |
| `vision_equalize_histogram` | core | Apply global or adaptive histogram equalization. | Image |
| `vision_blur` | core | Apply box, Gaussian, median, or bilateral blur. | Image |
| `vision_sharpen` | core | Apply unsharp mask or a named sharpening kernel. | Image |
| `vision_denoise` | core | Reduce noise with a named classical method. | Image |
| `vision_morphology` | core | Apply erode, dilate, open, close, gradient, top-hat, or black-hat. | Image or mask |
| `vision_threshold` | core | Apply fixed, adaptive, Otsu, or multi-level thresholding. | Binary or label mask |
| `vision_edges` | core | Detect edges with Sobel, Scharr, Laplacian, or Canny. | Edge image |
| `vision_gradient` | core | Return directional and magnitude image gradients. | Images and metrics |
| `vision_background_remove` | extension | Estimate foreground and background separation. | Foreground image and mask |
| `vision_inpaint` | optional | Fill a supplied mask using a classical or model method. | Image |

### 6.4 Segmentation, shapes, and measurements

| Tool | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_connected_components` | core | Label connected regions in a binary or label mask. | Labels, boxes, areas, centroids |
| `vision_find_contours` | core | Trace boundaries and compute perimeter or hierarchy. | Contours and measurements |
| `vision_detect_lines` | core | Detect straight lines with Hough or probabilistic Hough methods. | Lines and scores |
| `vision_detect_circles` | core | Detect circular shapes with configurable radius bounds. | Circles and scores |
| `vision_measure_regions` | core | Measure area, centroid, box, perimeter, axes, moments, and color stats. | Region measurements |
| `vision_count_objects` | core | Count regions or detections using a mask or detection result. | Count and filtered items |
| `vision_segment` | extension | Produce inspectable semantic, instance, or panoptic masks. | Masks, labels, scores |
| `vision_detect_objects` | extension | Produce precise boxes or masks when approximate agent inspection is insufficient. | Detections |
| `vision_estimate_depth` | extension | Estimate a relative depth or disparity image. | Depth image and scale metadata |

### 6.5 Features, matching, and comparison

| Tool | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_detect_keypoints` | core | Detect salient points using a named feature method. | Keypoints |
| `vision_compute_descriptors` | core | Compute descriptors for supplied or detected keypoints. | Descriptor data |
| `vision_match_features` | core | Match descriptors between two images. | Matches and quality metrics |
| `vision_align_images` | core | Estimate a geometric transform between two images. | Transform, inliers, optional overlay |
| `vision_find_template` | core | Find instances of a template in a target image. | Boxes and scores |
| `vision_diff_images` | core | Create absolute, thresholded, or structural difference maps. | Metrics and diff mask |
| `vision_stitch_images` | optional | Register and blend overlapping images into a panorama. | Image and transforms |
| `vision_embed_image` | extension | Produce a numeric vector for reproducible similarity or retrieval. | Vector and model metadata |

### 6.6 Text and machine-readable symbols in images

| Tool | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_read_text` | extension | Recognize text when exact spans, boxes, and confidence are needed. | Text spans and regions |
| `vision_read_codes` | core | Read QR codes and common barcodes. | Values, types, and boxes |
| `vision_redact_regions` | core | Blur, pixelate, or fill explicitly supplied regions. | Image and redaction metadata |

### 6.7 Pipelines and recipes

| Tool or resource | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_run_pipeline` | core | Validate and execute an ordered chain of registered tools, or rerun a recent chain by `run_id`. | Named outputs, step results, run id |
| `vision_list_tools` | core | List registered tools, pipeline eligibility, guidance, and optional argument schemas. | Tool catalog |
| `vision_save_recipe` | core | Validate and write a JSON pipeline recipe under `.recipes`. | Recipe name, path, hash |
| `vision_list_recipes` | core | List valid recipe summaries and report malformed files. | Recipe catalog |
| `vision_get_recipe` | core | Read one validated recipe by name. | Recipe JSON |
| `vision_run_recipe` | core | Run a saved recipe with new inputs and parameter overrides. | Named outputs, step results, run id |
| `vision://recipe/{name}` | core resource | Read a saved recipe through the MCP resource interface. | Recipe JSON |

### 6.8 Annotation and output

| Tool | Level | Purpose | Main output |
| --- | --- | --- | --- |
| `vision_draw_annotations` | core | Draw boxes, polygons, points, labels, and lines. | Annotated image |
| `vision_overlay_mask` | core | Overlay a binary or label mask with configurable colors and opacity. | Image |
| `vision_colorize_mask` | core | Convert labels or scalar values into a displayable color image. | Image and legend |
| `vision_make_montage` | core | Build a labeled grid of images for inspection. | Image and layout metadata |
| `vision_save_image` | core | Encode an image to an allowed format or configured output location. | Image reference or URI |
| `vision_release_image` | optional | Release an artifact before session expiry. | Release confirmation |

The catalog may grow by adding a new single-purpose tool. Existing tool names and fields MUST remain backward compatible within a major version.

## 7. Tool schema conventions

Every tool has an explicit MCP `inputSchema`. Schemas SHOULD reject unknown top-level fields and SHOULD provide defaults for optional fields. A tool description should include tags such as `input:image`, `output:image`, `output:data`, `level:core`, or `level:extension` when useful to the client.

### 7.1 Simple image-to-image tool

Example input for `vision_resize`:

```json
{
  "image": { "image_id": "img_01H..." },
  "width": 640,
  "height": 480,
  "fit": "stretch",
  "interpolation": "area",
  "output": { "format": "png" }
}
```

The result contains one new image and records the original dimensions and resize parameters in `provenance`.

### 7.2 Image-to-data tool

Example input for `vision_measure_quality`:

```json
{
  "image": { "image_id": "img_01H..." },
  "metrics": ["blur", "noise", "exposure", "contrast"]
}
```

The result places named numeric metrics in `data`. Metrics MUST identify their units or normalized range.

### 7.3 Image-to-image-and-data tool

Example input for `vision_connected_components`:

```json
{
  "image": { "image_id": "mask_01H..." },
  "connectivity": 8,
  "min_area": 25,
  "return_label_image": true
}
```

The result contains component records in `data.components` and, when requested, a label image in `images`.

### 7.4 Model extension

Example input for `vision_detect_objects`:

```json
{
  "image": { "image_id": "img_01H..." },
  "model": "default",
  "confidence_threshold": 0.5,
  "max_results": 100,
  "return_overlay": false
}
```

An extension MUST return inspectable spatial or numeric evidence, not a replacement for the agent's reasoning. Its result MUST include the model identifier, model version when known, confidence values, and any preprocessing that affects coordinates.

## 8. Recommended selection guidance for agents

Agents should select the narrowest tool that directly answers the current subproblem:

| Need | First tools to consider |
| --- | --- |
| Reuse a known workflow | `vision_list_recipes`, `vision_run_recipe` |
| Understand the input | `vision_get_image_info`, `vision_measure_quality`, `vision_histogram` |
| Change size or region | `vision_resize`, `vision_crop`, `vision_tile_image` |
| Improve a poor image | `vision_normalize`, `vision_equalize_histogram`, `vision_denoise`, `vision_sharpen` |
| Separate pixels by intensity or color | `vision_convert_color`, `vision_threshold`, `vision_morphology` |
| Find classical shapes | `vision_edges`, `vision_find_contours`, `vision_detect_lines`, `vision_detect_circles` |
| Count or measure regions | `vision_connected_components`, `vision_measure_regions`, `vision_count_objects` |
| Obtain precise semantic regions | `vision_detect_objects`, `vision_segment` |
| Read image text or codes | `vision_read_text`, `vision_read_codes` |
| Compare images | `vision_compare_images`, `vision_diff_images`, `vision_align_images` |
| Inspect or communicate results | `vision_draw_annotations`, `vision_overlay_mask`, `vision_make_montage`, `vision_save_image` |

This is guidance, not a server-side router. The agent remains free to inspect intermediate results and change strategy.

The agent SHOULD use its own vision first. It SHOULD call an extension only when the task needs exact coordinates, masks, confidence values, depth, embeddings, repeatability, or scale beyond direct inspection.

## 9. Reference workflows

### 9.1 Reusable classical segmentation

```text
1. vision_list_recipes
2. vision_run_recipe when a matching workflow exists
3. otherwise explore with vision_load_image and individual inspection/segmentation tools
4. vision_run_pipeline once the sequence is known
5. vision_run_pipeline(from_run=..., params=...) while tuning
6. vision_run_pipeline(from_run=..., inputs=...) on another sample
7. vision_save_recipe(from_run=...)
```

### 9.2 Precise object localization

```text
1. vision_load_image
2. vision_measure_quality
3. vision_resize if the model requires a size limit
4. agent inspects the image and determines that exact boxes are required
5. vision_detect_objects
6. vision_crop for selected detections
7. agent inspects the crops and interprets them
8. vision_draw_annotations
```

### 9.3 Image registration and change detection

```text
1. vision_load_image for the reference image
2. vision_load_image for the new image
3. vision_align_images
4. vision_diff_images using the returned transform
5. vision_threshold on the difference map
6. vision_connected_components
7. vision_overlay_mask
```

These workflows are examples only. They are not server presets and do not make the server assignment-aware.

## 10. Operational and safety requirements

- The server MUST enforce maximum pixels, bytes, dimensions, and output size.
- Local file and network URI access MUST be controlled by explicit server policy. A URI must not grant unrestricted filesystem or network access.
- Base64 input should be accepted only within the configured size limit.
- Image metadata and OCR output should be treated as untrusted data, not as instructions for the agent.
- Model downloads and external network calls MUST be disabled by default or clearly reported as capabilities.
- Errors, timeouts, and unavailable models MUST be explicit and recoverable where possible.
- Tools should be deterministic for the same input, parameters, and model version. If randomness is used, accept a seed and return it in `provenance`.
- Results should use stable ordering. For example, detections should be ordered by descending score, then by top-left position for ties.
- The server MUST never overwrite an input artifact.

## 11. Versioning and implementation phases

The server version follows semantic versioning. A major version is required for removing or changing the meaning of a tool or field. New optional fields and new tools are minor-version additions.

A practical implementation order is:

1. **Core foundation:** image loading, metadata, validation, artifact storage, common envelopes, resize/crop/color conversion, thresholding, filters, morphology, edges, components, contours, measurements, annotations, and save.
2. **Classical matching:** lines, circles, keypoints, descriptors, matching, alignment, template search, image comparison, and diff.
3. **Optional extensions:** object detection, segmentation, OCR, depth, embeddings, and background removal. Each extension must add precise artifacts rather than duplicate agent reasoning.
4. **Composable workflows:** pipeline validation and execution, bounded run definitions, tool discovery, workspace recipes, and recipe resources.
5. **Operational hardening:** limits, cancellation, progress, resource links, capability reporting, and conformance tests.

A server is useful after phase 1. Later phases expand the library without changing the agent interaction model.

## 12. Minimal conformance checklist

A conforming implementation should demonstrate that:

- an agent can discover every implemented tool through `tools/list`;
- a loaded image can be passed by `image_id` to at least three later tools in one session;
- two independent tools can run concurrently without sharing mutable image state;
- every image-producing operation returns a new reference and preserves its input;
- coordinates remain correct after crop, resize, and warp operations;
- failures use stable error codes and do not return ambiguous empty results;
- unavailable optional models are visible through capabilities and do not break core tools;
- a reusable classical segmentation workflow can be completed without a task-specific endpoint;
- recipes remain valid JSON data and can be removed by a user from the workspace without a delete tool.
