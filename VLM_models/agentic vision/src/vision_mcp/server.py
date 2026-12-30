"""MCP entry point and tool registration."""

from __future__ import annotations

import base64
import inspect
import json
from collections.abc import Callable
from functools import wraps
from typing import Annotated, Any, cast, get_type_hints

import cv2
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError
from mcp_types import (
    CallToolResult,
    ContentBlock,
    ImageContent,
    ResourceLink,
    TextContent,
    ToolAnnotations,
)
from pydantic import Field

from . import __version__
from .errors import VisionError
from .image_io import encode_image
from .pipeline import _load_recipe
from .registry import TOOLS as ALL_TOOLS
from .runtime import CONFIG, STORE
from .schemas import ToolResult

mcp = MCPServer(
    "vision-mcp",
    version=__version__,
    description="Deterministic image inspection, measurement, transformation, and annotation tools for agent vision.",
    instructions=(
        "The agent interprets images; this server computes precise evidence. "
        "Start with vision_load_image when an image is not already an artifact, then prefer "
        "{image_id} inputs for follow-up calls. Image inputs may also use an allowed file URI "
        "or base64 with mime_type. Coordinates use pixel origin (0, 0) at the top-left; x "
        "increases right, y increases down, and boxes use half-open bounds. Every call returns "
        "a structured envelope with images, data, warnings, and provenance. Generated images "
        "are immutable and available through vision://image/{image_id}; image-producing calls "
        "also include bounded inline previews when supported by the client. Operation failures "
        "set isError and include a stable error code. Use this server for exact coordinates, "
        "pixel measurements, deterministic transforms, masks, and inspectable output; use the "
        "agent's own visual reasoning for open-ended interpretation. For a new task, list saved "
        "recipes first and run a matching recipe. If none fits, explore with individual tools, "
        "write one pipeline once the chain is known, tune it with from_run, test it on another "
        "sample, and save it under .recipes."
    ),
)


@mcp.resource(
    "vision://image/{image_id}",
    name="vision_image",
    description="Read an immutable image artifact returned by a vision tool.",
)
def vision_image_resource(image_id: str) -> bytes:
    """Return the encoded bytes for a stored image artifact."""

    try:
        artifact = STORE.get(image_id)
    except VisionError as error:
        if error.code == "ARTIFACT_NOT_FOUND":
            raise ResourceNotFoundError(str(error)) from error
        raise

    return encode_image(
        artifact.array,
        format_name=artifact.mime_type.removeprefix("image/"),
    )


@mcp.resource(
    "vision://recipe/{name}",
    name="vision_recipe",
    description="Read a validated JSON recipe stored under the configured .recipes directory.",
)
def vision_recipe_resource(name: str) -> bytes:
    """Return the JSON bytes for a stored recipe."""

    try:
        return json.dumps(_load_recipe(name), indent=2, sort_keys=True).encode("utf-8")
    except VisionError as error:
        if error.code in {"NOT_FOUND", "INVALID_ARGUMENT", "INVALID_RECIPE"}:
            raise ResourceNotFoundError(str(error)) from error
        raise


def _tool_title(function: Callable[..., Any]) -> str:
    words = function.__name__.removeprefix("vision_").replace("_", " ")
    return f"Vision {words.title()}"


TOOL_GUIDANCE: dict[str, str] = {
    "vision_get_capabilities": "Use before selecting a tool when runtime limits or optional OpenCV dependencies matter. Returns supported formats, pixel/byte/artifact limits, preview limits, and SIFT/barcode availability.",
    "vision_load_image": "Use to decode and retain a new raster image. Returns one immutable image reference plus its source hash and creation timestamp.",
    "vision_get_image_info": "Use to inspect dimensions, channels, color space, alpha, dtype, value range, source hash, and resource URI without changing the image.",
    "vision_validate_image": "Use to check whether an artifact has supported dimensions/channels, finite values, contiguous storage, and read-only storage. Returns boolean validation facts.",
    "vision_measure_quality": "Use to quantify blur, local noise, exposure, contrast, mean saturation, and low/high clipping. Metrics are numeric heuristics, not a semantic quality judgment.",
    "vision_histogram": "Use to inspect intensity distribution, optionally within a mask or box. Channels are named after the image color space (red/green/blue, h/s/v, l/a/b, ...); OpenCV hue histograms span 0-180. Normalized values sum to one.",
    "vision_sample_pixels": "Use for exact pixel values at points, or deterministic samples within a box. Coordinates are integer pixels and out-of-bounds points fail rather than clamp.",
    "vision_compare_images": "Use for exact same-shape image comparison. Returns shape/identity status, mean absolute error, mean squared error, maximum error, and optionally a difference artifact.",
    "vision_release_image": "Use to release an artifact early when it is no longer needed. The image_id becomes invalid immediately and cannot be recovered.",
    "vision_resize": "Use to change dimensions with stretch, aspect-preserving contain, or aspect-preserving cover. Returns the output dimensions and scale/offset transform.",
    "vision_crop": "Use to extract one rectangular box or one polygonal region. The polygon result is its bounding box with non-polygon pixels filled by background.",
    "vision_pad": "Use to add borders using constant, reflected, replicated, or wrapped pixels. Returns new dimensions and the input offset in the result.",
    "vision_rotate": "Use to rotate counter-clockwise by degrees. Returns the affine transform and dimensions; expand controls whether the canvas grows to contain the result.",
    "vision_flip": "Use to mirror an image horizontally, vertically, or both. Returns one image with unchanged dimensions.",
    "vision_translate": "Use to shift pixels by x/y pixel offsets while preserving dimensions. Empty areas use the requested background and the result includes the affine matrix.",
    "vision_affine_transform": "Use when a known 2x3 affine matrix should control translation, rotation, scale, or shear. Returns output dimensions and the applied matrix.",
    "vision_perspective_warp": "Use for a known 3x3 homography or four corresponding source/destination corners. Returns output dimensions and the homography.",
    "vision_stack_images": "Use to concatenate images horizontally, vertically, or in a grid. Inputs are converted to RGB; data lists each input placement in output pixels.",
    "vision_tile_image": "Use to split a large image into overlapping artifacts for independent processing. Data lists each tile image_id and its source box; partial edge tiles are optional.",
    "vision_extract_patches": "Use for explicit boxes or a deterministic sliding-window patch set. Data lists each patch image_id and its source box.",
    "vision_convert_color": "Use to convert between RGB, RGBA, grayscale, HSV, HSL, Lab, and YCrCb. Returns the target color space and channel count; HSV/Lab outputs are numeric spaces, not display colors.",
    "vision_brightness_contrast": "Use for additive brightness, multiplicative contrast, and RGB saturation adjustment. Values are clipped to the 8-bit display range.",
    "vision_gamma": "Use for nonlinear intensity correction. Gamma greater than one darkens midtones and gamma below one brightens them.",
    "vision_normalize": "Use to linearly map observed intensities to a requested range, globally or independently per channel. Returns the input minimum and maximum.",
    "vision_equalize_histogram": "Use to improve grayscale or luminance contrast with global equalization or adaptive CLAHE. Adaptive mode uses clip_limit and tile_grid_size.",
    "vision_blur": "Use to smooth noise or detail with box, Gaussian, median, or bilateral filtering. kernel_size must be positive and odd.",
    "vision_sharpen": "Use to enhance edges with unsharp masking or a Laplacian method. amount controls strength and radius is a positive odd kernel size.",
    "vision_denoise": "Use to reduce noise with median, Gaussian, or non-local-means filtering. Non-local means is slower and strength controls its denoising amount.",
    "vision_morphology": "Use on grayscale or mask images for erosion, dilation, opening, closing, gradient, top-hat, or black-hat operations. The kernel size is positive and odd.",
    "vision_threshold": "Use to create an 8-bit mask from luminance or one channel (channel='s' with color_space='hsv', etc.): fixed, Otsu, triangle, mean/Gaussian adaptive, inclusive range (lower..upper; hue ranges may wrap), or multi_level which returns labels 0..len(levels). Nonzero output denotes foreground.",
    "vision_edges": "Use to produce a single-channel edge image with Canny, Sobel, Scharr, or Laplacian operators. Thresholds apply primarily to Canny.",
    "vision_gradient": "Use to compute four grayscale artifacts in order: horizontal derivative, vertical derivative, magnitude, and direction in degrees.",
    "vision_inpaint": "Use to fill nonzero pixels in a same-size mask with Telea or Navier-Stokes classical inpainting. The mask is interpreted as the region to replace.",
    "vision_connected_components": "Use to label nonzero mask regions and filter them by area. Returns component boxes, areas, centroids, and optionally a relabeled image artifact.",
    "vision_find_contours": "Use to trace mask boundaries with selectable retrieval hierarchy and approximation. Returns area, perimeter, bounding box, parent index, and contour points.",
    "vision_detect_lines": "Use for straight-line evidence from a mask or edge image. Probabilistic results contain endpoints, length, and angle in degrees; standard results contain rho, theta_degrees, and endpoints.",
    "vision_detect_circles": "Use for circular-shape detection with the Hough transform. Returns center pixel coordinates and radius in pixels.",
    "vision_measure_regions": "Use to measure mask regions: area, perimeter, box, centroid, moments, ellipse, convex-hull solidity, circularity, extent, rotated-box aspect ratio and orientation, and hole count/area. Optional filters drop regions by shape; labels=true measures each label value of a label image separately; source_image adds mean, std, and median color.",
    "vision_count_objects": "Use as a compact nonzero-region count with area filtering. Returns the count and the selected component geometry.",
    "vision_detect_keypoints": "Use to locate classical ORB, SIFT, or AKAZE keypoints. Returns point geometry, response, angle in degrees, octave, and class ID; this is not semantic object detection.",
    "vision_compute_descriptors": "Use to compute ORB, SIFT, or AKAZE descriptors at supplied points or detected points. Returns keypoint geometry plus descriptor values as bounded base64 bytes with dtype and shape metadata.",
    "vision_match_features": "Use to match local features between two images with Lowe ratio filtering. Returns match indices, distances, corresponding source/target points, and keypoint counts.",
    "vision_align_images": "Use to estimate an affine or homography transform mapping the moving image onto the reference image. Returns match/inlier counts, inlier ratio, matrix, and optionally a warped overlay.",
    "vision_find_template": "Use to find repeated appearances of a smaller template with normalized correlation or squared difference and non-maximum suppression. Returns scored boxes in image coordinates.",
    "vision_diff_images": "Use to create an absolute grayscale difference or thresholded mask for equal-shaped images. Returns mean/max difference and changed-pixel count.",
    "vision_stitch_images": "Use to blend two or more images with explicit pixel offsets, or let OpenCV estimate a panorama when offsets are omitted. Returns the stitched artifact and explicit placements when supplied.",
    "vision_draw_annotations": "Use to render boxes, polygons/contours, points, lines, circles, or text onto a copy. Each annotation may set its own color, thickness, filled, and label (drawn on a colored tag); text may set a background color. Measured regions can be supplied directly with a label template, avoiding copied coordinates. Input pixels are unchanged.",
    "vision_overlay_mask": "Use to blend a same-size nonzero mask over an image with a color and opacity. Returns an RGB visualization artifact.",
    "vision_colorize_mask": "Use to turn a scalar or label image into an RGB false-color visualization. The input is normalized to 8-bit before the named colormap is applied.",
    "vision_redact_regions": "Use to blur, pixelate, or fill explicitly selected boxes/polygons. Returns the redacted image and the number of selected regions and affected pixels.",
    "vision_make_montage": "Use to inspect several artifacts together in a labeled grid. Images are resized into fixed cells and data records each source placement.",
    "vision_save_image": "Use to encode an artifact as PNG, JPEG, WebP, or TIFF. With output_path it writes only beneath an allowed output root; without one it returns bounded base64 data.",
    "vision_read_codes": "Use to read QR codes and, when the OpenCV barcode module is installed, barcodes. Returns decoded text, code type, bounding box, and QR polygon coordinates.",
    "vision_color_range_mask": "Use to segment by color: selects pixels inside inclusive per-channel bounds (OpenCV HSV/HSL hue is 0-179, S/V 0-255; Lab is 8-bit scaled). Several ranges are OR-combined and a hue range with lower > upper wraps across 0/180 (e.g. hue lower 170, upper 10 selects hues on both sides of 0). Returns a 0/255 mask plus pixel count and area fraction.",
    "vision_split_channels": "Use to inspect or threshold a single channel such as HSV hue or saturation. Optionally converts first; returns one grayscale artifact per channel with its name, min, max, and mean.",
    "vision_merge_channels": "Use to recombine single-channel artifacts in order into gray, RGB/RGBA, HSV, HSL, Lab, or YCrCb, optionally converting the result back to RGB for display.",
    "vision_mask_logic": "Use to combine binary masks: and/or/xor over two or more masks, not for one mask, or subtract to remove every later mask from the first. Nonzero input pixels count as selected.",
    "vision_apply_mask": "Use to isolate masked pixels: keeps pixels under the mask and fills the rest with background or makes them transparent, optionally cropping to the mask bounding box.",
    "vision_create_mask": "Use to rasterize filled boxes, polygons, and circles into a 0/255 mask sized explicitly or to match a reference image. Useful for regions of interest, exclusions, and mask logic.",
    "vision_region_stats": "Use instead of sampling many pixels: returns per-channel mean, std, min, max, median, and percentiles over the whole image, a mask, a box, or each label of a label image. Hue channels also report a circular mean (0-179) that handles hue wrap-around at 0/180.",
    "vision_compare_masks": "Use to score a candidate mask (mask_a) against a reference mask (mask_b). Returns IoU, Dice, precision, recall, and TP/FP/FN pixel counts, optionally with a green/red/blue error visualization.",
    "vision_line_profile": "Use to read pixel values along a line, e.g. to locate edges or measure intensity transitions. Returns evenly spaced samples with position, distance, and per-channel values plus a summary.",
    "vision_transform_points": "Use to map coordinates between images: applies a 2x3 affine or 3x3 homography matrix returned by other tools, or output = input * scale + offset, optionally inverted. Boxes return transformed corners and axis-aligned bounds.",
    "vision_distance_transform": "Use on a mask to measure how deep each pixel lies inside its object. Returns a normalized distance image (optionally a marker label image) plus core peaks where distance >= peak_ratio * max; peaks approximate object centers for touching objects.",
    "vision_watershed": "Use when touching or overlapping objects merge into one mask region. Seeds come from distance-transform peaks (peak_ratio) or an explicit marker label image; returns a uint16 label image and per-region area, box, and centroid. Measure labels with vision_measure_regions labels=true.",
    "vision_flood_fill": "Use to grow a region from seed points across similar pixels. floating compares neighbors, fixed compares to the seed; tolerance is per channel in color_space units. Returns the combined mask and per-seed area and box.",
    "vision_grabcut": "Use to cut out one foreground object from a rough box and/or foreground/background seed masks using color models (seeded, deterministic). Returns a 0/255 foreground mask.",
    "vision_kmeans_colors": "Use to find dominant colors or quantize an image. Seeded k-means in Lab (default), RGB, or HSV; clusters are ordered by pixel share. Returns a quantized RGB image, a uint16 label image (1..k, 0 outside mask), and cluster colors and fractions.",
    "vision_classify_colors": "Use when the expected colors are known: assigns each pixel to the nearest named palette color (Lab delta E or RGB distance), leaving pixels beyond max_distance unassigned (0). Returns a label image, a palette visualization, and per-class pixel counts.",
    "vision_detect_blobs": "Use to find spot-like objects such as dots, spots, holes, or cells. blob uses OpenCV SimpleBlobDetector with area/circularity/convexity/inertia filters; peaks finds local intensity maxima separated by min_distance (useful on distance-transform output).",
    "vision_contour_ops": "Use to post-process mask shapes: simplify polygons (epsilon pixels), convex hulls, rotated minimum-area boxes, minimum enclosing circles, fill interior holes, or thin to a one-pixel skeleton. Returns a mask of the result plus shape geometry.",
    "vision_image_arithmetic": "Use for pixelwise add, subtract, multiply, absdiff, weighted blend, min, or max of same-size images, or to paste/alpha-composite image_b onto image_a at x/y. Values saturate to 0-255; an optional mask limits where the result applies.",
    "vision_run_pipeline": "Use once the sequence of tools is known. It runs the sequence in one server call, validates references before execution, returns a run_id, and accepts from_run with new inputs or parameters for fast tuning. Use return_mode=all while tuning and save a successful run as a recipe.",
    "vision_list_tools": "Use when planning a pipeline and the available tool arguments or outputs are uncertain. It lists the registered tools, use-when guidance, pipeline eligibility, and optional JSON argument schemas.",
    "vision_save_recipe": "Use after a pipeline works on representative inputs. Saves a validated, model-independent JSON recipe under .recipes; prefer from_run so the tuned definition does not need to be sent again. The server never deletes recipe files.",
    "vision_list_recipes": "Use first for a new image task. It lists saved recipe names, descriptions, inputs, tunable parameters, outputs, and tools so an agent can reuse a matching workflow.",
    "vision_get_recipe": "Use to inspect the full JSON of one named recipe before adapting or running it.",
    "vision_run_recipe": "Use to run a saved recipe by name with new image inputs and optional parameter overrides. Returns the same outputs and run_id as a pipeline run.",
}


PARAMETER_GUIDANCE: dict[str, str] = {
    "image": "Input raster image: prefer image_id from an earlier call, or use an allowed URI or base64 plus mime_type.",
    "image_a": "First input raster image; use image_id for an existing artifact.",
    "image_b": "Second input raster image; use image_id for an existing artifact.",
    "images": "One or more input raster images; use image_id references for artifacts already loaded in this session.",
    "mask": "Raster mask aligned to the image; nonzero pixels select the foreground or region to process.",
    "source_image": "Optional same-size source image, used for region color statistics or as the watershed topography.",
    "reference": "Reference raster image that defines the target coordinate system.",
    "moving": "Raster image to transform so it aligns with the reference image.",
    "template": "Smaller raster patch to locate inside the image.",
    "output": "Optional encoding and inline-preview preferences for a generated image.",
    "width": "Output width in pixels.",
    "height": "Output height in pixels.",
    "x": "Horizontal pixel offset or coordinate; positive values move right.",
    "y": "Vertical pixel offset or coordinate; positive values move down.",
    "angle": "Rotation angle in degrees counter-clockwise.",
    "box": "Half-open pixel box with x, y, width, and height.",
    "boxes": "List of half-open pixel boxes in the input image.",
    "polygon": "Polygon vertices in input-image pixel coordinates; at least three points are required.",
    "polygons": "List of polygons in input-image pixel coordinates; each needs at least three points.",
    "points": "Pixel points or polygon vertices using top-left origin coordinates.",
    "source_points": "Four source-image corner points corresponding by index to destination_points.",
    "destination_points": "Four output-image points corresponding by index to source_points.",
    "matrix": "Explicit affine 2x3 or perspective 3x3 transform matrix, depending on the tool.",
    "background": "Fill color for pixels outside the source image, selected polygon, or mask.",
    "color": "Fill or drawing color as 8-bit channel values, in RGB/RGBA order.",
    "color_map": "Named false-color map used to render scalar values.",
    "threshold": "Intensity or match threshold; the tool description specifies its units and direction.",
    "max_results": "Maximum number of result records to return.",
    "max_matches": "Maximum number of feature matches to return.",
    "max_keypoints": "Maximum number of keypoints to detect or describe.",
    "max_lines": "Maximum number of detected lines to return.",
    "max_circles": "Maximum number of detected circles to return.",
    "max_contours": "Maximum number of contour records to return.",
    "max_points_per_contour": "Maximum number of points to serialize for each contour; long contours are simplified.",
    "max_descriptor_bytes": "Maximum raw descriptor payload size before base64 encoding.",
    "metrics": "Quality metrics to calculate; omit to calculate all supported metrics.",
    "bins": "Number of histogram bins from 2 through 4096.",
    "channel": "Histogram: all channels or luminance. Threshold: a channel name such as h, s, v, red, or l, or a zero-based index; omit to use luminance.",
    "normalized": "Whether histogram counts should be normalized to fractions.",
    "region": "Half-open pixel box restricting where samples or statistics are taken.",
    "fit": "Resize policy: stretch, contain with letterboxing, or cover with cropping.",
    "interpolation": "Resampling kernel used during geometric resizing.",
    "top": "Number of pixels to add above the image.",
    "bottom": "Number of pixels to add below the image.",
    "left": "Number of pixels to add to the left of the image.",
    "right": "Number of pixels to add to the right of the image.",
    "direction": "Axis or layout direction for the operation.",
    "columns": "Number of columns in a grid or montage.",
    "gap": "Pixel gap between placed images.",
    "tile_width": "Tile width in source-image pixels.",
    "tile_height": "Tile height in source-image pixels.",
    "overlap": "Tile overlap in pixels; must be smaller than both tile dimensions.",
    "include_partial": "Whether edge tiles smaller than the requested size are included.",
    "patch_width": "Sliding-window patch width in pixels.",
    "patch_height": "Sliding-window patch height in pixels.",
    "stride": "Sliding-window step in pixels.",
    "mode": "Named operation mode; the tool description lists its valid choices.",
    "method": "Algorithm or filter method; the tool description lists its valid choices.",
    "brightness": "Additive brightness adjustment in 8-bit intensity units.",
    "contrast": "Nonnegative multiplicative contrast factor.",
    "saturation": "Nonnegative multiplicative RGB saturation factor.",
    "gamma": "Positive gamma exponent for intensity correction.",
    "minimum": "Lower endpoint of the requested normalization range.",
    "maximum": "Upper endpoint of the requested normalization range.",
    "per_channel": "Whether normalization is calculated independently for each channel.",
    "clip_limit": "Positive CLAHE contrast clipping limit.",
    "tile_grid_size": "Number of CLAHE tiles along each image axis.",
    "kernel_size": "Positive odd filter or structuring-element size in pixels.",
    "sigma": "Gaussian or filter spread parameter.",
    "sigma_color": "Bilateral filter color-domain spread.",
    "sigma_space": "Bilateral filter spatial spread.",
    "amount": "Nonnegative sharpening strength.",
    "strength": "Method-specific blur, denoise, or redaction strength.",
    "operation": "Named operation to apply; the tool description lists its valid choices.",
    "iterations": "Positive number of repeated operation iterations.",
    "shape": "Structuring-element shape.",
    "invert": "Invert the resulting mask or selection when true.",
    "block_size": "Positive odd neighborhood size for adaptive thresholding.",
    "c": "Constant subtracted by adaptive thresholding.",
    "low_threshold": "Lower edge threshold, primarily for Canny.",
    "high_threshold": "Upper edge threshold, primarily for Canny.",
    "operator": "Gradient operator, such as Sobel or Scharr.",
    "connectivity": "Mask neighborhood connectivity, usually 4 or 8.",
    "return_label_image": "Whether to return a relabeled connected-component image artifact.",
    "retrieval": "Contour hierarchy retrieval mode.",
    "approximation": "Contour point approximation mode.",
    "dp": "Inverse accumulator resolution ratio for Hough circle detection.",
    "min_distance": "Minimum distance in pixels between detections (circle centers or peaks).",
    "param1": "Primary detector threshold parameter.",
    "param2": "Accumulator threshold parameter.",
    "min_radius": "Minimum circle radius in pixels; zero means unconstrained.",
    "max_radius": "Maximum circle radius in pixels; zero means unconstrained.",
    "ratio_test": "Lowe ratio threshold between zero and one for feature matching.",
    "transform": "Alignment transform family: affine or homography.",
    "min_matches": "Minimum accepted feature matches required for alignment.",
    "ransac_threshold": "RANSAC reprojection threshold in pixels.",
    "return_overlay": "Whether alignment should also return the warped moving image.",
    "return_diff": "Whether image comparison should also return a pixel-difference artifact.",
    "offsets": "Explicit image placements in output pixel coordinates.",
    "annotations": "Annotation objects: type=box with box; polygon or contour with points; point with point and optional radius; line with start/end; circle with center/radius; or text with origin/text and optional scale and background. Any annotation may set color, thickness, filled (box/polygon/circle), and label.",
    "regions": "Measured region records containing a box; each becomes a box annotation and may receive a label from label_template.",
    "label_template": "Optional region label template with {label}, {id}, and {index} placeholders.",
    "thickness": "Positive drawing thickness in pixels.",
    "opacity": "Mask overlay opacity from zero to one.",
    "labels": "Montage: optional caption per image in input order. Region tools: a label image whose nonzero values define separate regions, or true to treat the input image as a label image.",
    "cell_width": "Montage cell width in pixels.",
    "cell_height": "Montage cell height in pixels.",
    "output_path": "Optional output file path, restricted to configured output roots.",
    "code_types": "Code families to scan: qr and/or barcode.",
    "max_samples": "Maximum number of pixel samples to return.",
    "min_area": "Minimum region area in pixels; smaller regions are omitted.",
    "max_area": "Optional maximum region area in pixels; larger regions are omitted.",
    "include_preview": "Whether a bounded inline preview may be included in the MCP content result.",
    "ranges": "Inclusive color ranges, OR-combined. Each has lower and upper lists with one value per channel of color_space; omitted trailing channels are unconstrained.",
    "color_space": "Color space to operate in: native keeps the stored encoding; rgb, gray, hsv, hsl, lab, and ycrcb convert first using OpenCV 8-bit conventions.",
    "masks": "Binary mask images of equal size; nonzero pixels are selected.",
    "transparent": "Return RGBA with unselected pixels fully transparent instead of filling them.",
    "crop_to_mask": "Crop the result to the bounding box of the selected pixels.",
    "circles": "Filled circles, each with center and radius in pixels.",
    "weight": "Blend weight of image_b from zero to one; only used by blend.",
    "convert_to_rgb": "Convert the merged image back to RGB for display when color_space is not RGB.",
    "filters": "Optional shape filters; regions outside any given min/max bound are omitted.",
    "max_regions": "Maximum number of regions to return.",
    "max_labels": "Maximum number of distinct labels to process.",
    "percentiles": "Percentiles from 0 to 100 to report per channel in addition to the median.",
    "mask_a": "Candidate binary mask; nonzero pixels are selected.",
    "mask_b": "Reference binary mask of the same size; nonzero pixels are selected.",
    "return_visualization": "Whether to also return a visualization image.",
    "start": "Line start point in pixel coordinates.",
    "end": "Line end point in pixel coordinates.",
    "samples": "Number of evenly spaced samples; defaults to one per pixel of line length.",
    "scale_x": "Horizontal scale applied before offset_x when no matrix is given.",
    "scale_y": "Vertical scale applied before offset_y when no matrix is given.",
    "offset_x": "Horizontal offset added after scaling when no matrix is given.",
    "offset_y": "Vertical offset added after scaling when no matrix is given.",
    "metric": "Distance metric: Euclidean l2, city-block l1, or chessboard.",
    "peak_ratio": "Fraction of the maximum distance a pixel must reach to seed an object core, in (0, 1]. Lower values split fewer objects.",
    "return_markers": "Whether to also return the peak marker label image.",
    "markers": "Optional label image of watershed seeds; nonzero values inside the mask seed separate regions.",
    "seeds": "Seed points where region growing starts.",
    "tolerance": "Maximum per-channel difference, as one value or one per channel.",
    "foreground_mask": "Optional mask of pixels that are certainly foreground.",
    "background_mask": "Optional mask of pixels that are certainly background.",
    "k": "Number of color clusters, 1-64.",
    "attempts": "Number of seeded k-means restarts; the best compactness wins.",
    "max_fit_pixels": "Maximum pixels sampled deterministically to fit clusters; every pixel is still assigned.",
    "palette": "Named reference colors, each with name and 8-bit RGB color.",
    "max_distance": "Optional maximum color distance for assignment; farther pixels get label 0.",
    "polarity": "Whether to detect light spots, dark spots, or both.",
    "min_circularity": "Optional minimum blob circularity from 0 to 1.",
    "min_convexity": "Optional minimum blob convexity from 0 to 1.",
    "min_inertia_ratio": "Optional minimum blob inertia ratio from 0 (line) to 1 (circle).",
    "epsilon": "Maximum polygon simplification error in pixels.",
    "lower": "Inclusive lower bound for range thresholding, in channel units.",
    "upper": "Inclusive upper bound for range thresholding; below lower wraps only for hue.",
    "levels": "Ascending cut points for multi_level thresholding; output label i counts cut points <= value.",
    "steps": "Ordered pipeline step objects with id, registered tool name, and arguments containing $input, $ref, or $param references.",
    "params": "Runtime overrides for declared pipeline parameters; from_run uses these without resending the steps.",
    "parameters": "Pipeline parameter specifications with type, default, description, and optional numeric bounds; recipe saving may also use this to update parameter documentation.",
    "input_descriptions": "Descriptions for named image inputs referenced with $input.",
    "outputs": "Named pipeline output references, for example $ref to a previous step image or data value.",
    "from_run": "Recent pipeline run id returned by vision_run_pipeline or vision_run_recipe; reuses its definition for tuning or saving.",
    "dry_run": "Validate references, parameters, capacity, and tool arguments without executing image operations or storing a run.",
    "return_mode": "outputs returns named outputs; all also returns every completed step result for tuning.",
    "release_intermediates": "Release generated images that are not returned as outputs after a successful run.",
    "category": "Optional tool module category filter used by vision_list_tools.",
    "name": "Recipe or tool name. Recipe names use lowercase letters, digits, and hyphens.",
    "include_schemas": "Include JSON argument and common output schemas in vision_list_tools results.",
    "query": "Optional case-insensitive text filter over recipe summaries.",
    "description": "Human-readable recipe description explaining when the workflow applies.",
    "pipeline": "A complete recipe pipeline definition with inputs, parameters, ordered steps, and named outputs.",
    "overwrite": "Allow vision_save_recipe to replace an existing recipe with the same name.",
}


def _tool_description(function: Callable[..., Any]) -> str:
    summary = inspect.cleandoc(function.__doc__ or "").strip()
    guidance = TOOL_GUIDANCE.get(function.__name__, "Use this deterministic core tool for exact image evidence.")
    common = (
        "All image inputs accept an existing image_id, an allowed URI, or base64 image data "
        "with mime_type. Returns a structured envelope; generated images are immutable and "
        "available as image references, resource links, and bounded previews. Coordinates use "
        "pixel origin at the top-left."
    )
    return f"{summary}\n\n{guidance}\n\n{common}"


def _preview_content(image: dict[str, Any]) -> ImageContent | None:
    if image.get("color_space") not in {"gray", "srgb"}:
        return None
    try:
        artifact = STORE.get(str(image["image_id"]))
        height, width = artifact.array.shape[:2]
        scale = min(1.0, CONFIG.max_preview_side / max(height, width))
        preview = artifact.array
        if scale < 1.0:
            preview = cv2.resize(
                preview,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        encoded = encode_image(preview, format_name="png")
    except (KeyError, ValueError, VisionError, cv2.error):
        return None
    return ImageContent(
        data=base64.b64encode(encoded).decode("ascii"),
        mime_type="image/png",
    )


def _as_call_tool_result(payload: dict[str, Any], *, include_preview: bool = True) -> CallToolResult:
    envelope = ToolResult.model_validate(payload)
    structured = envelope.model_dump(mode="json", exclude_none=True)
    content: list[ContentBlock] = [
        TextContent(
            text=json.dumps(structured, separators=(",", ":"), allow_nan=True)
        )
    ]
    if envelope.ok:
        preview_count = 0
        for image in structured["images"]:
            image_id = str(image["image_id"])
            resource_uri = image.get("resource_uri") or f"vision://image/{image_id}"
            if include_preview and preview_count < CONFIG.max_previews:
                preview = _preview_content(image)
                if preview is not None:
                    content.append(preview)
                    preview_count += 1
                    continue
            # Clients render links as a second attachment, so only link images that lack a preview.
            content.append(
                ResourceLink(
                    name=image_id,
                    uri=resource_uri,
                    title="Vision image output",
                    description="Immutable image artifact produced by this tool call.",
                    mime_type=image.get("mime_type"),
                )
            )
    return CallToolResult(
        content=content,
        structured_content=structured,
        is_error=not envelope.ok,
    )


def _wrap_tool(function: Callable[..., Any]) -> Callable[..., CallToolResult]:
    @wraps(function)
    def registered(*args: Any, **kwargs: Any) -> CallToolResult:
        try:
            payload = function(*args, **kwargs)
        except VisionError as error:
            payload = {"ok": False, "error": error.as_dict()}
        except (ValueError, TypeError, cv2.error) as error:
            payload = {"ok": False, "error": VisionError("INVALID_ARGUMENT", str(error)).as_dict()}
        except Exception as error:  # noqa: BLE001 - the MCP boundary must remain stable
            payload = {
                "ok": False,
                "error": VisionError(
                    "INTERNAL_ERROR",
                    f"tool {function.__name__} failed",
                    details={"exception": type(error).__name__},
                ).as_dict(),
            }
        try:
            bound = inspect.signature(function).bind_partial(*args, **kwargs)
            output = bound.arguments.get("output")
            include_preview = getattr(output, "include_preview", True)
            if isinstance(output, dict):
                include_preview = output.get("include_preview", True)
        except (TypeError, ValueError):
            include_preview = True
        return _as_call_tool_result(payload, include_preview=bool(include_preview))

    signature = inspect.signature(function, eval_str=True)
    annotations = get_type_hints(function, include_extras=True)
    parameters = [
        parameter.replace(
            annotation=Annotated[
                annotations.get(parameter.name, parameter.annotation),
                Field(
                    description=PARAMETER_GUIDANCE.get(
                        parameter.name,
                        f"Tool parameter {parameter.name}.",
                    )
                ),
            ]
        )
        for parameter in signature.parameters.values()
    ]
    annotations["return"] = Annotated[CallToolResult, ToolResult]
    registered.__annotations__ = annotations
    registered_any = cast(Any, registered)
    registered_any.__signature__ = signature.replace(
        parameters=parameters,
        return_annotation=annotations["return"],
    )
    return cast(Callable[..., CallToolResult], registered)


def _callables(functions: list[Any]) -> list[Callable[..., Any]]:
    return [cast(Callable[..., Any], function) for function in functions]


_tools: list[Callable[..., Any]] = _callables(ALL_TOOLS)

_write_tools = {"vision_save_image", "vision_save_recipe"}

for _tool in [
    *_tools,
]:
    mcp.add_tool(
        _wrap_tool(_tool),
        title=_tool_title(_tool),
        description=_tool_description(_tool),
        annotations=ToolAnnotations(
            title=_tool_title(_tool),
            read_only_hint=_tool.__name__ not in _write_tools | {"vision_release_image"},
            destructive_hint=_tool.__name__ == "vision_release_image",
            idempotent_hint=_tool.__name__ not in _write_tools | {"vision_release_image"},
            open_world_hint=False,
        ),
    )


def main() -> None:
    mcp.run("stdio")