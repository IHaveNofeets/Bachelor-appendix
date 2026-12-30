"""Pipeline execution, tool discovery, and file-backed recipe tools."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, get_type_hints

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, create_model

from . import __version__
from .artifacts import STORE
from .errors import VisionError, failure
from .pipeline_runtime import RUNS
from .runtime import CONFIG
from .schemas import ImageInput, PipelineDefinition, PipelineParameter, ToolResult

PIPELINE_TOOLS = {
    "vision_run_pipeline",
    "vision_list_tools",
    "vision_save_recipe",
    "vision_list_recipes",
    "vision_get_recipe",
    "vision_run_recipe",
}
_REFERENCE_KEYS = {"$input", "$ref", "$param"}
_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_OUTPUT_ESTIMATES = {
    "vision_gradient": 4,
    "vision_split_channels": 4,
    "vision_extract_patches": 16,
    "vision_tile_image": 16,
}
_create_model: Any = create_model


def _registry() -> tuple[dict[str, Any], set[str]]:
    from .registry import PIPELINE_ALLOWED_TOOLS, TOOL_MAP

    return TOOL_MAP, PIPELINE_ALLOWED_TOOLS


def _error(code: str, message: str, **details: Any) -> dict[str, Any]:
    return failure(VisionError(code, message, details=details))


def _definition_dict(definition: PipelineDefinition) -> dict[str, Any]:
    return definition.model_dump(mode="json", exclude_none=True)


def _normalize_definition(
    *,
    steps: list[dict[str, Any]] | None,
    input_descriptions: dict[str, str] | None,
    parameters: dict[str, dict[str, Any]] | None,
    outputs: dict[str, Any] | None,
) -> PipelineDefinition:
    if steps is None:
        raise VisionError("INVALID_ARGUMENT", "steps are required for a new pipeline")
    descriptions = {
        name: {"description": description}
        for name, description in (input_descriptions or {}).items()
    }
    payload = {
        "inputs": descriptions,
        "parameters": parameters or {},
        "steps": steps,
        "outputs": outputs or {},
    }
    try:
        definition = PipelineDefinition.model_validate(payload)
    except ValidationError as exc:
        raise VisionError(
            "INVALID_ARGUMENT",
            "pipeline definition is invalid",
            details={"errors": exc.errors()},
        ) from exc
    if len(definition.steps) > CONFIG.max_pipeline_steps:
        raise VisionError(
            "LIMIT_EXCEEDED",
            "pipeline has too many steps",
            details={"steps": len(definition.steps), "max_steps": CONFIG.max_pipeline_steps},
        )
    return definition


def _reference_parts(value: Any, *, location: str) -> tuple[str, str]:
    if not isinstance(value, str) or not value:
        raise VisionError("INVALID_ARGUMENT", f"{location} reference must be a non-empty string")
    parts = value.split(".")
    if len(parts) < 2 or parts[0] != "steps":
        raise VisionError(
            "INVALID_ARGUMENT",
            f"{location} must use steps.<id>[.<output>...]",
            details={"reference": value},
        )
    return parts[1], ".".join(parts[2:])


def _validate_reference(
    marker: str,
    value: Any,
    *,
    location: str,
    step_ids: dict[str, int],
    step_index: int | None,
    input_names: set[str],
    parameter_names: set[str],
) -> None:
    if marker == "$input":
        if not isinstance(value, str) or value not in input_names:
            raise VisionError(
                "INVALID_ARGUMENT",
                f"{location} references an unknown pipeline input",
                details={"input": value, "available": sorted(input_names)},
            )
        return
    if marker == "$param":
        if not isinstance(value, str) or value not in parameter_names:
            raise VisionError(
                "INVALID_ARGUMENT",
                f"{location} references an unknown pipeline parameter",
                details={"parameter": value, "available": sorted(parameter_names)},
            )
        return
    step_id, output_path = _reference_parts(value, location=location)
    if step_id not in step_ids:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"{location} references an unknown step",
            details={"step": step_id, "available": list(step_ids)},
        )
    if step_index is not None and step_ids[step_id] >= step_index:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"{location} references a later step",
            details={"step": step_id, "current_step": step_index},
        )
    if output_path:
        first = output_path.split(".")[0]
        if first not in {"images", "data", "provenance"}:
            raise VisionError(
                "INVALID_ARGUMENT",
                f"{location} references an unsupported step output",
                details={"output": first},
            )


def _validate_references(
    value: Any,
    *,
    location: str,
    step_ids: dict[str, int],
    step_index: int | None,
    input_names: set[str],
    parameter_names: set[str],
) -> None:
    if isinstance(value, dict):
        markers = _REFERENCE_KEYS.intersection(value)
        if markers:
            if len(value) != 1 or len(markers) != 1:
                raise VisionError(
                    "INVALID_ARGUMENT",
                    f"{location} reference objects must contain exactly one marker",
                )
            marker = next(iter(markers))
            _validate_reference(
                marker,
                value[marker],
                location=location,
                step_ids=step_ids,
                step_index=step_index,
                input_names=input_names,
                parameter_names=parameter_names,
            )
            return
        for key, child in value.items():
            _validate_references(
                child,
                location=f"{location}.{key}",
                step_ids=step_ids,
                step_index=step_index,
                input_names=input_names,
                parameter_names=parameter_names,
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _validate_references(
                child,
                location=f"{location}[{index}]",
                step_ids=step_ids,
                step_index=step_index,
                input_names=input_names,
                parameter_names=parameter_names,
            )


def _validate_definition(definition: PipelineDefinition) -> None:
    step_ids: dict[str, int] = {}
    for index, step in enumerate(definition.steps):
        if step.id in step_ids:
            raise VisionError("INVALID_ARGUMENT", f"duplicate pipeline step id {step.id!r}")
        step_ids[step.id] = index
        if step.tool not in _registry()[1]:
            raise VisionError(
                "INVALID_ARGUMENT",
                f"step {step.id!r} uses a tool that cannot run inside a pipeline",
                details={"tool": step.tool},
            )
        _validate_references(
            step.args,
            location=f"steps.{step.id}.args",
            step_ids=step_ids,
            step_index=index,
            input_names=set(definition.inputs),
            parameter_names=set(definition.parameters),
        )
    for name, output in definition.outputs.items():
        _validate_references(
            output,
            location=f"outputs.{name}",
            step_ids=step_ids,
            step_index=None,
            input_names=set(definition.inputs),
            parameter_names=set(definition.parameters),
        )
    for name, parameter in definition.parameters.items():
        if parameter.minimum is not None and parameter.maximum is not None and parameter.minimum > parameter.maximum:
            raise VisionError(
                "INVALID_ARGUMENT",
                f"parameter {name!r} has an invalid range",
            )
        _validate_parameter(name, parameter, parameter.default)


def _validate_parameter(name: str, specification: PipelineParameter, value: Any) -> Any:
    kind = specification.type
    valid = {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
    }[kind]
    if not valid:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"parameter {name!r} must be a {kind}",
            details={"value_type": type(value).__name__},
        )
    if specification.minimum is not None and isinstance(value, (int, float)) and value < specification.minimum:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"parameter {name!r} is below its minimum",
            details={"minimum": specification.minimum, "value": value},
        )
    if specification.maximum is not None and isinstance(value, (int, float)) and value > specification.maximum:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"parameter {name!r} is above its maximum",
            details={"maximum": specification.maximum, "value": value},
        )
    return value


def _resolve_parameters(
    definition: PipelineDefinition,
    overrides: dict[str, Any] | None,
    base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    values = {name: deepcopy(parameter.default) for name, parameter in definition.parameters.items()}
    if base:
        values.update(deepcopy(base))
    for name, value in (overrides or {}).items():
        if name not in definition.parameters:
            raise VisionError("INVALID_ARGUMENT", f"unknown pipeline parameter {name!r}")
        values[name] = deepcopy(value)
    for name, parameter in definition.parameters.items():
        values[name] = _validate_parameter(name, parameter, values[name])
    return values


def _normalize_inputs(
    inputs: dict[str, Any] | None,
    names: set[str],
    *,
    require_all: bool = True,
) -> dict[str, dict[str, Any]]:
    supplied = inputs or {}
    unknown = set(supplied) - names
    if unknown:
        raise VisionError(
            "INVALID_ARGUMENT",
            "pipeline received unknown input names",
            details={"unknown": sorted(unknown), "available": sorted(names)},
        )
    normalized: dict[str, dict[str, Any]] = {}
    for name in names:
        if name not in supplied:
            if not require_all:
                continue
            raise VisionError("INVALID_ARGUMENT", f"pipeline input {name!r} is required")
        try:
            image = supplied[name] if isinstance(supplied[name], ImageInput) else ImageInput.model_validate(supplied[name])
            normalized[name] = {"image_id": STORE.resolve(image).image_id}
        except (ValidationError, VisionError) as exc:
            if isinstance(exc, VisionError):
                raise
            raise VisionError(
                "INVALID_ARGUMENT",
                f"pipeline input {name!r} is not a valid image input",
                details={"error": str(exc)},
            ) from exc
    return normalized


def _lookup(result_map: dict[str, dict[str, Any]], path: str) -> Any:
    step_id, output_path = _reference_parts(path, location="$ref")
    value: Any = result_map[step_id]
    if output_path:
        for part in output_path.split("."):
            if isinstance(value, list):
                try:
                    value = value[int(part)]
                except (ValueError, IndexError) as exc:
                    raise VisionError("INVALID_ARGUMENT", f"reference path {path!r} has no list item {part!r}") from exc
            elif isinstance(value, dict) and part in value:
                value = value[part]
            else:
                raise VisionError("INVALID_ARGUMENT", f"reference path {path!r} does not exist")
    if isinstance(value, dict) and "image_id" in value:
        return {"image_id": value["image_id"]}
    return deepcopy(value)


def _resolve_value(value: Any, result_map: dict[str, dict[str, Any]], inputs: dict[str, dict[str, Any]], params: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        markers = _REFERENCE_KEYS.intersection(value)
        if markers:
            marker = next(iter(markers))
            if marker == "$input":
                return deepcopy(inputs[value[marker]])
            if marker == "$param":
                return deepcopy(params[value[marker]])
            return _lookup(result_map, value[marker])
        return {key: _resolve_value(child, result_map, inputs, params) for key, child in value.items()}
    if isinstance(value, list):
        return [_resolve_value(child, result_map, inputs, params) for child in value]
    return deepcopy(value)


def _resolve_static_value(value: Any, inputs: dict[str, dict[str, Any]], params: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        markers = _REFERENCE_KEYS.intersection(value)
        if markers:
            marker = next(iter(markers))
            if marker == "$input":
                return deepcopy(inputs[value[marker]])
            if marker == "$param":
                return deepcopy(params[value[marker]])
            return deepcopy(value)
        return {key: _resolve_static_value(child, inputs, params) for key, child in value.items()}
    if isinstance(value, list):
        return [_resolve_static_value(child, inputs, params) for child in value]
    return deepcopy(value)


def _contains_reference(value: Any) -> bool:
    if isinstance(value, dict):
        if _REFERENCE_KEYS.intersection(value):
            return True
        return any(_contains_reference(child) for child in value.values())
    if isinstance(value, list):
        return any(_contains_reference(child) for child in value)
    return False


def _validate_static_arguments(step_id: str, tool: Any, arguments: dict[str, Any]) -> None:
    signature = inspect.signature(tool, eval_str=True)
    annotations = get_type_hints(tool, include_extras=True)
    accepted = set(signature.parameters)
    unknown = set(arguments) - accepted
    if unknown:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"step {step_id!r} has unknown arguments",
            details={"unknown": sorted(unknown), "tool": tool.__name__},
        )
    missing = [
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.default is inspect.Parameter.empty and parameter.name not in arguments
    ]
    if missing:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"step {step_id!r} is missing required arguments",
            details={"missing": missing, "tool": tool.__name__},
        )
    for name, value in arguments.items():
        if _contains_reference(value):
            continue
        annotation = annotations.get(name, signature.parameters[name].annotation)
        try:
            TypeAdapter(annotation).validate_python(value)
        except (TypeError, ValueError, ValidationError) as exc:
            raise VisionError(
                "INVALID_ARGUMENT",
                f"step {step_id!r} argument {name!r} is invalid",
                details={"tool": tool.__name__, "error": str(exc)},
            ) from exc


def _argument_model(tool: Any) -> tuple[Any, dict[str, Any]]:
    signature = inspect.signature(tool, eval_str=True)
    annotations = get_type_hints(tool, include_extras=True)
    fields: dict[str, tuple[Any, Any]] = {}
    for parameter in signature.parameters.values():
        annotation = annotations.get(parameter.name, parameter.annotation)
        default = parameter.default if parameter.default is not inspect.Parameter.empty else ...
        fields[parameter.name] = (annotation, Field(default=default))
    model = _create_model(
        f"{tool.__name__}PipelineArguments",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    return model, annotations


def _validate_tool_arguments(step_id: str, tool: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    model, _ = _argument_model(tool)
    try:
        validated = model.model_validate(arguments)
    except ValidationError as exc:
        raise VisionError(
            "INVALID_ARGUMENT",
            f"step {step_id!r} arguments are invalid",
            details={"step": step_id, "tool": tool.__name__, "errors": exc.errors()},
        ) from exc
    return validated.model_dump(exclude_unset=True)


def _collect_image_refs(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if "image_id" in value and "mime_type" in value:
            found.append(value)
        else:
            for child in value.values():
                found.extend(_collect_image_refs(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_collect_image_refs(child))
    return found


def _step_summary(step: dict[str, Any], result: dict[str, Any], elapsed_ms: float) -> dict[str, Any]:
    return {
        "id": step["id"],
        "tool": step["tool"],
        "elapsed_ms": elapsed_ms,
        "images": len(result.get("images", [])),
        "data_keys": sorted(result.get("data", {})),
        "warnings": result.get("warnings", []),
    }


def _release_unkept(produced_ids: set[str], keep_ids: set[str]) -> None:
    for image_id in produced_ids - keep_ids:
        try:
            STORE.release(image_id)
        except VisionError:
            pass


def _pipeline_failure(error: VisionError, completed: list[dict[str, Any]], failed_step: str | None = None) -> dict[str, Any]:
    payload = failure(error)
    payload["data"] = {"completed_steps": completed}
    if failed_step is not None:
        payload["data"]["failed_step"] = failed_step
    return payload


def _execute_pipeline(
    definition: PipelineDefinition,
    inputs: dict[str, Any] | None,
    params: dict[str, Any] | None,
    *,
    base_inputs: dict[str, dict[str, Any]] | None = None,
    base_params: dict[str, Any] | None = None,
    dry_run: bool = False,
    return_mode: Literal["outputs", "all"] = "outputs",
    release_intermediates: bool = True,
) -> dict[str, Any]:
    _validate_definition(definition)
    if return_mode not in {"outputs", "all"}:
        return _error("INVALID_ARGUMENT", "return_mode must be outputs or all")
    try:
        normalized_inputs = base_inputs or _normalize_inputs(inputs, set(definition.inputs))
        if inputs is not None and base_inputs is not None:
            normalized_inputs = {
                **base_inputs,
                **_normalize_inputs(inputs, set(definition.inputs), require_all=False),
            }
        normalized_inputs = _normalize_inputs(normalized_inputs, set(definition.inputs))
        values = _resolve_parameters(definition, params, base_params)
        estimate = sum(_OUTPUT_ESTIMATES.get(step.tool, 1) for step in definition.steps)
        STORE.ensure_capacity(estimate)
    except VisionError as error:
        return _pipeline_failure(error, [])
    if dry_run:
        tool_map, _ = _registry()
        for step in definition.steps:
            static_arguments = _resolve_static_value(step.args, normalized_inputs, values)
            _validate_static_arguments(step.id, tool_map[step.tool], static_arguments)
        return {
            "ok": True,
            "images": [],
            "data": {
                "dry_run": True,
                "steps": [{"id": step.id, "tool": step.tool} for step in definition.steps],
                "parameters": values,
                "outputs": definition.outputs,
            },
            "warnings": [],
            "provenance": {
                "tool": "vision_run_pipeline",
                "tool_version": __version__,
                "inputs": [value["image_id"] for value in normalized_inputs.values()],
                "deterministic": True,
                "parameters": {"dry_run": True},
            },
        }

    tool_map, _ = _registry()
    result_map: dict[str, dict[str, Any]] = {}
    completed: list[dict[str, Any]] = []
    step_results: dict[str, dict[str, Any]] = {}
    produced_ids: set[str] = set()
    started = time.perf_counter()
    for step in definition.steps:
        try:
            arguments = _resolve_value(step.args, result_map, normalized_inputs, values)
            validated_arguments = _validate_tool_arguments(step.id, tool_map[step.tool], arguments)
        except VisionError as resolve_error:
            return _pipeline_failure(resolve_error, completed, step.id)
        step_started = time.perf_counter()
        try:
            result = tool_map[step.tool](**validated_arguments)
        except VisionError as call_error:
            return _pipeline_failure(call_error, completed, step.id)
        except Exception as exc:  # noqa: BLE001 - pipeline boundaries return stable errors
            return _pipeline_failure(
                VisionError(
                    "INTERNAL_ERROR",
                    f"step {step.id!r} failed",
                    details={"exception": type(exc).__name__, "tool": step.tool},
                ),
                completed,
                step.id,
            )
        if not isinstance(result, dict) or not result.get("ok", False):
            error_data = result.get("error", {}) if isinstance(result, dict) else {}
            step_error = VisionError(
                error_data.get("code", "INTERNAL_ERROR"),
                error_data.get("message", f"step {step.id!r} failed"),
                retryable=bool(error_data.get("retryable", False)),
                details={**error_data.get("details", {}), "step": step.id, "tool": step.tool},
            )
            return _pipeline_failure(step_error, completed, step.id)
        elapsed_ms = (time.perf_counter() - step_started) * 1000
        result_map[step.id] = result
        step_results[step.id] = result
        produced_ids.update(
            image["image_id"] for image in result.get("images", []) if "image_id" in image
        )
        completed.append(_step_summary(step.model_dump(mode="json"), result, elapsed_ms))

    output_refs = definition.outputs or {"result": {"$ref": f"steps.{definition.steps[-1].id}"}}
    try:
        named_outputs = {
            name: _resolve_value(reference, result_map, normalized_inputs, values)
            for name, reference in output_refs.items()
        }
    except VisionError as error:
        return _pipeline_failure(error, completed)
    run = RUNS.put(_definition_dict(definition), normalized_inputs, values)
    returned_values = step_results if return_mode == "all" else named_outputs
    image_refs = _collect_image_refs(returned_values)
    unique_images: list[dict[str, Any]] = []
    seen: set[str] = set()
    for image in image_refs:
        if image["image_id"] not in seen:
            unique_images.append(image)
            seen.add(image["image_id"])
    if release_intermediates:
        _release_unkept(produced_ids, seen if return_mode == "outputs" else produced_ids)
    return {
        "ok": True,
        "images": unique_images,
        "data": {
            "run_id": run.run_id,
            "outputs": named_outputs,
            "steps": step_results if return_mode == "all" else completed,
            "parameters": values,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "return_mode": return_mode,
        },
        "warnings": [],
        "provenance": {
            "tool": "vision_run_pipeline",
            "tool_version": __version__,
            "inputs": list(normalized_inputs.values()),
            "deterministic": True,
            "parameters": {"return_mode": return_mode, "release_intermediates": release_intermediates},
        },
    }


def vision_run_pipeline(
    steps: list[dict[str, Any]] | None = None,
    inputs: dict[str, ImageInput] | None = None,
    params: dict[str, Any] | None = None,
    parameters: dict[str, dict[str, Any]] | None = None,
    input_descriptions: dict[str, str] | None = None,
    outputs: dict[str, Any] | None = None,
    from_run: str | None = None,
    dry_run: bool = False,
    return_mode: Literal["outputs", "all"] = "outputs",
    release_intermediates: bool = True,
) -> dict[str, Any]:
    """Run a validated ordered tool chain, or rerun a recent chain with new inputs or parameters."""

    try:
        if from_run is not None:
            if steps is not None or parameters is not None or outputs is not None or input_descriptions is not None:
                return _error("INVALID_ARGUMENT", "from_run cannot be combined with a new pipeline definition")
            run = RUNS.get(from_run)
            definition = PipelineDefinition.model_validate(run.definition)
            result = _execute_pipeline(
                definition,
                inputs,
                params,
                base_inputs=run.inputs,
                base_params=run.params,
                dry_run=dry_run,
                return_mode=return_mode,
                release_intermediates=release_intermediates,
            )
        else:
            definition = _normalize_definition(
                steps=steps,
                input_descriptions=input_descriptions or {name: "Raster image input." for name in (inputs or {})},
                parameters=parameters,
                outputs=outputs,
            )
            result = _execute_pipeline(
                definition,
                inputs,
                params,
                dry_run=dry_run,
                return_mode=return_mode,
                release_intermediates=release_intermediates,
            )
        return result
    except VisionError as error:
        return _error(error.code, error.message, **(error.details or {}))


def _tool_schema(tool: Any) -> dict[str, Any]:
    from .server import PARAMETER_GUIDANCE

    signature = inspect.signature(tool, eval_str=True)
    annotations = get_type_hints(tool, include_extras=True)
    fields: dict[str, tuple[Any, Any]] = {}
    for parameter in signature.parameters.values():
        annotation = annotations.get(parameter.name, parameter.annotation)
        default = parameter.default if parameter.default is not inspect.Parameter.empty else ...
        fields[parameter.name] = (
            annotation,
            Field(
                default=default,
                description=PARAMETER_GUIDANCE.get(parameter.name, f"Tool parameter {parameter.name}."),
            ),
        )
    model = _create_model(
        f"{tool.__name__}ToolArguments",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    return model.model_json_schema()


def vision_list_tools(
    category: str | None = None,
    name: str | None = None,
    include_schemas: bool = False,
) -> dict[str, Any]:
    """List registered tools, pipeline eligibility, descriptions, and optional argument schemas."""

    tool_map, allowed = _registry()
    from .server import TOOL_GUIDANCE

    records = []
    for tool_name, tool in tool_map.items():
        tool_category = tool.__module__.rsplit(".", 1)[-1]
        if category is not None and category != tool_category:
            continue
        if name is not None and name != tool_name:
            continue
        record: dict[str, Any] = {
            "name": tool_name,
            "category": tool_category,
            "description": inspect.cleandoc(tool.__doc__ or "").strip(),
            "use_when": TOOL_GUIDANCE.get(tool_name, "Use this deterministic tool for exact image evidence."),
            "can_be_pipeline_step": tool_name in allowed,
        }
        if include_schemas:
            record["input_schema"] = _tool_schema(tool)
            record["output_schema"] = ToolResult.model_json_schema()
        records.append(record)
    return {
        "ok": True,
        "images": [],
        "data": {"count": len(records), "tools": records},
        "warnings": [],
        "provenance": {
            "tool": "vision_list_tools",
            "tool_version": __version__,
            "inputs": [],
            "deterministic": True,
            "parameters": {"category": category, "name": name, "include_schemas": include_schemas},
        },
    }


def _recipe_dir() -> Path:
    directory = CONFIG.recipe_dir.resolve()
    if not any(directory == root or directory.is_relative_to(root) for root in CONFIG.allowed_output_roots):
        raise VisionError("PERMISSION_DENIED", "recipe directory is outside the configured output roots")
    return directory


def _recipe_path(name: str) -> Path:
    if not _NAME_PATTERN.fullmatch(name):
        raise VisionError("INVALID_ARGUMENT", "recipe name must contain lowercase letters, digits, and single hyphens")
    directory = _recipe_dir()
    path = (directory / f"{name}.json").resolve()
    if path.parent != directory:
        raise VisionError("PERMISSION_DENIED", "recipe path is outside the recipe directory")
    return path


def _load_recipe_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise VisionError("NOT_FOUND", f"recipe {path.stem!r} could not be read") from exc
    if len(raw) > CONFIG.max_recipe_bytes:
        raise VisionError("LIMIT_EXCEEDED", "recipe exceeds the configured byte limit")
    try:
        payload = json.loads(raw.decode("utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("recipe must be a JSON object")
        definition = _recipe_definition(payload)
        _validate_definition(definition)
    except (KeyError, ValueError, TypeError, json.JSONDecodeError, ValidationError) as exc:
        raise VisionError("INVALID_RECIPE", f"recipe {path.stem!r} is invalid", details={"error": str(exc)}) from exc
    return payload


def _recipe_definition(payload: dict[str, Any]) -> PipelineDefinition:
    fields = {name: payload.get(name, {}) for name in ("inputs", "parameters", "steps", "outputs")}
    return PipelineDefinition.model_validate(fields)


def _load_recipe(name: str) -> dict[str, Any]:
    return _load_recipe_file(_recipe_path(name))


def _recipe_summary(name: str, payload: dict[str, Any], *, invalid: str | None = None) -> dict[str, Any]:
    if invalid is not None:
        return {"name": name, "valid": False, "error": invalid}
    pipeline = payload
    return {
        "name": payload.get("name", name),
        "description": payload.get("description", ""),
        "valid": True,
        "inputs": pipeline.get("inputs", {}),
        "parameters": pipeline.get("parameters", {}),
        "outputs": sorted(pipeline.get("outputs", {})),
        "tools": [step["tool"] for step in pipeline.get("steps", [])],
    }


def vision_list_recipes(query: str | None = None) -> dict[str, Any]:
    """List valid recipes and report malformed recipe files without stopping discovery."""

    try:
        directory = _recipe_dir()
        if not directory.exists():
            summaries: list[dict[str, Any]] = []
        else:
            summaries = []
            for path in sorted(directory.glob("*.json")):
                try:
                    payload = _load_recipe_file(path)
                    summary = _recipe_summary(path.stem, payload)
                except VisionError as error:
                    summary = _recipe_summary(path.stem, {}, invalid=error.message)
                if query is None or query.lower() in json.dumps(summary, sort_keys=True).lower():
                    summaries.append(summary)
    except VisionError as error:
        return failure(error)
    return {
        "ok": True,
        "images": [],
        "data": {"count": len(summaries), "recipes": summaries, "directory": str(directory)},
        "warnings": [],
        "provenance": {"tool": "vision_list_recipes", "tool_version": __version__, "inputs": [], "deterministic": True},
    }


def vision_get_recipe(name: str) -> dict[str, Any]:
    """Return one validated recipe definition by its workspace name."""

    try:
        payload = _load_recipe(name)
    except VisionError as error:
        return failure(error)
    return {
        "ok": True,
        "images": [],
        "data": {"recipe": payload},
        "warnings": [],
        "provenance": {"tool": "vision_get_recipe", "tool_version": __version__, "inputs": [], "deterministic": True},
    }


def _recipe_payload(
    name: str,
    description: str,
    definition: PipelineDefinition,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": name,
        "description": description,
        **_definition_dict(definition),
        "metadata": {
            "server_version": __version__,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(metadata or {}),
        },
    }


def vision_save_recipe(
    name: str,
    description: str,
    from_run: str | None = None,
    pipeline: dict[str, Any] | None = None,
    parameters: dict[str, dict[str, Any]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate and save a pipeline recipe under the configured workspace .recipes directory."""

    try:
        if CONFIG.recipe_readonly:
            raise VisionError("PERMISSION_DENIED", "recipe saving is disabled by VISION_RECIPE_READONLY")
        if (from_run is None) == (pipeline is None):
            raise VisionError("INVALID_ARGUMENT", "provide exactly one of from_run or pipeline")
        if from_run is not None:
            run = RUNS.get(from_run)
            definition = PipelineDefinition.model_validate(run.definition)
            current_parameters = {
                name: {
                    **definition.parameters[name].model_dump(mode="json"),
                    "default": value,
                }
                for name, value in run.params.items()
                if name in definition.parameters
            }
            if parameters:
                current_parameters.update(parameters)
            definition = PipelineDefinition.model_validate({**run.definition, "parameters": current_parameters})
            _validate_definition(definition)
        else:
            pipeline_payload = dict(pipeline or {})
            if parameters is not None:
                pipeline_payload["parameters"] = parameters
            definition = PipelineDefinition.model_validate(pipeline_payload)
            _validate_definition(definition)
        path = _recipe_path(name)
        if path.exists() and not overwrite:
            raise VisionError("ALREADY_EXISTS", f"recipe {name!r} already exists")
        payload = _recipe_payload(name, description, definition, metadata={"tools": [step.tool for step in definition.steps]})
        encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        if len(encoded) > CONFIG.max_recipe_bytes:
            raise VisionError("LIMIT_EXCEEDED", "recipe exceeds the configured byte limit")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_bytes(encoded)
        temporary.replace(path)
    except (ValidationError, OSError) as exc:
        return _error("INVALID_RECIPE", "recipe could not be saved", error=str(exc))
    except VisionError as error:
        return failure(error)
    digest = hashlib.sha256(encoded).hexdigest()
    return {
        "ok": True,
        "images": [],
        "data": {"name": name, "path": str(path), "bytes": len(encoded), "sha256": digest, "recipe": payload},
        "warnings": [],
        "provenance": {"tool": "vision_save_recipe", "tool_version": __version__, "inputs": [], "deterministic": True, "parameters": {"overwrite": overwrite}},
    }


def vision_run_recipe(
    name: str,
    inputs: dict[str, ImageInput] | None = None,
    params: dict[str, Any] | None = None,
    return_mode: Literal["outputs", "all"] = "outputs",
    release_intermediates: bool = True,
) -> dict[str, Any]:
    """Run a validated saved recipe with optional image and parameter overrides."""

    try:
        payload = _load_recipe(name)
        definition = _recipe_definition(payload)
        result = _execute_pipeline(
            definition,
            inputs,
            params,
            dry_run=False,
            return_mode=return_mode,
            release_intermediates=release_intermediates,
        )
        if result.get("ok"):
            result["data"]["recipe"] = name
            result["provenance"]["tool"] = "vision_run_recipe"
        return result
    except VisionError as error:
        return failure(error)
