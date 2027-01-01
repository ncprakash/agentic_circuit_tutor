from PIL import Image

from .vision import ask_vision_json

INSPECT_PROMPT = """
Inspect this complete circuit diagram for a school-level electricity question.
Identify the visible components, and the details that are ambiguous or too small
to determine reliably at this resolution.

Coordinates must be normalized to the image: top-left is (0,0), bottom-right is (1,1).
Only return regions that genuinely need closer inspection. Maximum 5 regions.
Rank them with `priority`, where 1.0 is the most important to re-inspect.
Do not infer electrical connectivity from a visual crossing unless a junction is visible.
"""

INSPECT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "observations": {"type": "array", "items": {"type": "string"}},
        "uncertain_regions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "x1": {"type": "number"},
                    "y1": {"type": "number"},
                    "x2": {"type": "number"},
                    "y2": {"type": "number"},
                    "reason": {"type": "string"},
                    "priority": {"type": "number"},
                },
                "required": ["x1", "y1", "x2", "y2", "reason", "priority"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "observations", "uncertain_regions"],
    "additionalProperties": False,
}

ZOOM_PROMPT = """
You are re-inspecting a cropped, magnified region of a circuit diagram.
Describe only what is visually supported, focusing on the stated uncertainty.
If the crop does not contain enough evidence, say so rather than guessing.
"""

ZOOM_SCHEMA = {
    "type": "object",
    "properties": {
        "finding": {"type": "string"},
        "switch_state": {
            "type": "string",
            "enum": ["open", "closed", "not_applicable", "uncertain"],
        },
        "visible_symbols": {"type": "array", "items": {"type": "string"}},
        "connection_evidence": {"type": "array", "items": {"type": "string"}},
        "still_uncertain": {"type": "boolean"},
    },
    "required": [
        "finding",
        "switch_state",
        "visible_symbols",
        "connection_evidence",
        "still_uncertain",
    ],
    "additionalProperties": False,
}


def clamp(v):
    return max(0.0, min(1.0, float(v)))


def crop_region(image: Image.Image, region: dict) -> Image.Image:
    w, h = image.size
    x1, y1 = clamp(region["x1"]), clamp(region["y1"])
    x2, y2 = clamp(region["x2"]), clamp(region["y2"])
    left, top = int(x1 * w), int(y1 * h)
    right, bottom = int(x2 * w), int(y2 * h)
    # Avoid tiny or invalid crops
    if right - left < 20 or bottom - top < 20:
        raise ValueError("The selected zoom region is too small.")
    crop = image.crop((left, top, right, bottom))
    # Enlarge crop for close inspection; this does not add new visual information.
    return crop.resize((crop.width * 2, crop.height * 2))


def run_zoom_agent(image: Image.Image, max_regions: int = 3):
    initial = ask_vision_json(image, INSPECT_PROMPT, INSPECT_SCHEMA)

    regions = sorted(
        initial.get("uncertain_regions", []),
        key=lambda r: r.get("priority", 0),
        reverse=True,
    )[:max_regions]
    zoom_results = []

    for index, region in enumerate(regions, start=1):
        try:
            crop = crop_region(image, region)
            result = ask_vision_json(
                crop,
                ZOOM_PROMPT + "\nReason for inspection: " + str(region.get("reason", "")),
                ZOOM_SCHEMA,
            )
            zoom_results.append(
                {"region_number": index, "region": region, "reinspection": result}
            )
        except Exception as exc:
            zoom_results.append(
                {"region_number": index, "region": region, "error": str(exc)}
            )

    return initial, zoom_results
