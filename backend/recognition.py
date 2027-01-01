from PIL import Image

from .vision import ask_vision_json

GRAPH_PROMPT = """
Analyze this circuit diagram and produce a symbolic electrical graph.
Use the image and the additional zoom findings as evidence.

Rules:
- A node means an electrically connected junction, not simply a visual crossing.
- Each ordinary two-terminal component connects exactly two node IDs.
- Use component types such as battery, bulb, resistor, switch, wire, ammeter, voltmeter.
- Include wires only when useful to represent connectivity; normally connected
  wire segments should be merged into the same node.
- Switch state must be open, closed or uncertain.
- Do not invent missing wires or junction dots.
- If polarity is unclear, use null for the battery terminal fields.
- If the topology cannot be determined, say so explicitly in notes.
- Keep confidence conservative. Put the visual evidence for each component in
  its evidence field.
"""

GRAPH_SCHEMA = {
    "type": "object",
    "properties": {
        "nodes": {"type": "array", "items": {"type": "string"}},
        "components": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "type": {"type": "string"},
                    "terminals": {"type": "array", "items": {"type": "string"}},
                    "state": {"type": ["string", "null"]},
                    "label": {"type": ["string", "null"]},
                    "confidence": {"type": "number"},
                    "evidence": {"type": ["string", "null"]},
                },
                "required": [
                    "id",
                    "type",
                    "terminals",
                    "state",
                    "label",
                    "confidence",
                    "evidence",
                ],
                "additionalProperties": False,
            },
        },
        "battery_positive_node": {"type": ["string", "null"]},
        "battery_negative_node": {"type": ["string", "null"]},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "nodes",
        "components",
        "battery_positive_node",
        "battery_negative_node",
        "notes",
    ],
    "additionalProperties": False,
}


def extract_graph(image: Image.Image, zoom_results: list) -> dict:
    prompt = GRAPH_PROMPT + "\nZoom inspection evidence:\n" + str(zoom_results)
    return ask_vision_json(image, prompt, GRAPH_SCHEMA)
