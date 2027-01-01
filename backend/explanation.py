from .vision import ask_text

TUTOR_SYSTEM = "You explain school-level electricity accurately and cautiously."


def generate_explanation(graph: dict, verification: dict) -> str:
    prompt = f"""
You are a patient middle-school physics tutor.
Explain the circuit using ONLY the supplied extracted graph and verification result.
Do not invent components, connections, current values, voltage values, or component behaviour.
If verification is uncertain or partial, clearly say what is uncertain and what visual detail is needed.
Use simple language, short paragraphs, and this structure:
1. What components were identified?
2. What is the path electricity can follow?
3. What does the verification establish?
4. What should the student learn?
Avoid saying a bulb definitely lights unless the graph and assumptions support that conclusion.

Circuit graph:
{graph}

Verification:
{verification}
"""
    return ask_text(prompt, system=TUTOR_SYSTEM)
