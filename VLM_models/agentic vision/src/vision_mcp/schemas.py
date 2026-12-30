"""Pydantic models shared by MCP tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImageInput(BaseModel):
    """A stored image reference or an explicitly supplied raster image payload."""

    model_config = ConfigDict(extra="forbid")

    image_id: str | None = Field(
        default=None,
        description="Opaque image artifact ID returned by an earlier Vision MCP call; preferred for follow-up calls.",
    )
    uri: str | None = Field(
        default=None,
        description="File URI or path within the configured input roots.",
    )
    base64: str | None = Field(
        default=None,
        description="Base64-encoded PNG, JPEG, WebP, or TIFF image payload.",
    )
    mime_type: str | None = Field(
        default=None,
        description="MIME type for base64 input, for example image/png; required with base64.",
    )

    @model_validator(mode="after")
    def validate_source(self) -> ImageInput:
        sources = [self.image_id is not None, self.uri is not None, self.base64 is not None]
        if sum(sources) != 1:
            raise ValueError("image input must specify exactly one of image_id, uri, or base64")
        if self.base64 is not None and not self.mime_type:
            raise ValueError("mime_type is required for base64 image input")
        return self


class OutputOptions(BaseModel):
    """Encoding preferences shared by image-producing tools."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["png", "jpeg", "webp", "tiff"] = Field(
        default="png",
        description="Output encoding. PNG is lossless and is the default.",
    )
    quality: int = Field(
        default=90,
        ge=1,
        le=100,
        description="Lossy JPEG/WebP quality from 1 to 100; ignored for PNG/TIFF.",
    )
    include_preview: bool = Field(
        default=True,
        description="Whether the MCP result may include a bounded inline preview of the generated image.",
    )


class Point(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float = Field(description="Horizontal pixel coordinate; origin is the image's top-left corner.")
    y: float = Field(description="Vertical pixel coordinate; increases downward from the top-left corner.")


class Box(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: int = Field(ge=0, description="Left pixel coordinate of the half-open box.")
    y: int = Field(ge=0, description="Top pixel coordinate of the half-open box.")
    width: int = Field(gt=0, description="Box width in pixels; right edge is x + width and is excluded.")
    height: int = Field(gt=0, description="Box height in pixels; bottom edge is y + height and is excluded.")


class Circle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    center: Point = Field(description="Circle center in pixel coordinates.")
    radius: float = Field(gt=0, description="Circle radius in pixels.")


class ColorRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lower: list[float] = Field(
        min_length=1,
        max_length=4,
        description="Inclusive lower bound per channel in the selected color space. For OpenCV HSV/HSL hue (0-179), lower > upper wraps around 0, e.g. 170..10 selects hues on both sides of 0.",
    )
    upper: list[float] = Field(
        min_length=1,
        max_length=4,
        description="Inclusive upper bound per channel; must have the same length as lower.",
    )


class PaletteColor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, description="Class name reported for pixels assigned to this color.")
    color: list[int] = Field(min_length=3, max_length=3, description="Reference color as 8-bit RGB values.")


class RegionFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_aspect_ratio: float | None = Field(default=None, description="Minimum rotated-rectangle long/short side ratio (>= 1).")
    max_aspect_ratio: float | None = Field(default=None, description="Maximum rotated-rectangle long/short side ratio.")
    min_circularity: float | None = Field(default=None, description="Minimum 4*pi*area/perimeter^2 (1 is a perfect circle).")
    max_circularity: float | None = Field(default=None, description="Maximum circularity.")
    min_solidity: float | None = Field(default=None, description="Minimum area / convex-hull area (1 is fully convex).")
    max_solidity: float | None = Field(default=None, description="Maximum solidity.")
    min_extent: float | None = Field(default=None, description="Minimum area / bounding-box area.")
    max_extent: float | None = Field(default=None, description="Maximum extent.")
    max_area: float | None = Field(default=None, description="Maximum contour area in pixels.")


class PipelineInputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(
        default="Raster image input for this pipeline.",
        description="Human-readable description of the named pipeline input.",
    )


class PipelineParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["string", "integer", "number", "boolean", "array", "object"] = Field(
        description="Runtime value type for this parameter."
    )
    default: Any = Field(description="Default value used when no override is supplied.")
    description: str = Field(description="Human-readable description of the tunable value.")
    minimum: float | None = Field(default=None, description="Optional inclusive numeric minimum.")
    maximum: float | None = Field(default=None, description="Optional inclusive numeric maximum.")


class PipelineStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, description="Unique step identifier used by later references.")
    tool: str = Field(min_length=1, description="Registered vision tool to invoke.")
    args: dict[str, Any] = Field(description="Tool arguments, including structured pipeline references.")


class PipelineDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    inputs: dict[str, PipelineInputSpec] = Field(
        default_factory=dict,
        description="Named image inputs referenced with $input.",
    )
    parameters: dict[str, PipelineParameter] = Field(
        default_factory=dict,
        description="Tunable values referenced with $param.",
    )
    steps: list[PipelineStep] = Field(
        min_length=1,
        description="Ordered tool calls executed from first to last.",
    )
    outputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Named references returned by the pipeline.",
    )


class ImageRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    image_id: str
    mime_type: str
    width: int
    height: int
    channels: int
    color_space: str
    has_alpha: bool
    resource_uri: str | None = None


class ToolErrorInfo(BaseModel):
    """Stable, agent-actionable information about an expected tool failure."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(description="Stable error code such as INVALID_ARGUMENT or INVALID_IMAGE.")
    message: str = Field(description="Human-readable explanation of the failure.")
    retryable: bool = Field(description="Whether retrying without changing the request may succeed.")
    details: dict[str, Any] = Field(default_factory=dict, description="Machine-readable failure details.")


class ToolResult(BaseModel):
    """Structured envelope returned by every Vision MCP tool."""

    model_config = ConfigDict(extra="forbid")

    ok: bool = Field(description="True when the requested operation completed successfully.")
    images: list[ImageRef] = Field(
        default_factory=list,
        description="Immutable image artifacts produced by the operation; use their image_id for follow-up calls.",
    )
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Operation-specific measurements, coordinates, parameters, or status values.",
    )
    warnings: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Non-fatal issues or applied limits that may affect interpretation.",
    )
    provenance: dict[str, Any] = Field(
        default_factory=dict,
        description="Tool name, version, input artifact IDs, determinism, and effective parameters.",
    )
    error: ToolErrorInfo | None = Field(
        default=None,
        description="Present only when ok is false.",
    )


def image_ref_dict(ref: ImageRef | dict[str, object]) -> dict[str, object]:
    if isinstance(ref, ImageRef):
        return ref.model_dump(exclude_none=True)
    return dict(ref)