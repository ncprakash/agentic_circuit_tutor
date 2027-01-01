from collections import defaultdict, deque

# The source supplies the circuit; it is not part of the external path we search.
# If it were added as an edge, every BFS from the positive to the negative
# terminal would succeed trivially by stepping straight through the source,
# and an open switch elsewhere in the loop would never be detected.
SOURCE_TYPES = {"battery", "cell", "voltage_source", "power_supply", "supply"}


def verify_circuit(graph: dict) -> dict:
    """
    Conservative topology checks.
    Assumes graph components are represented as edges between electrical nodes.
    This is a first prototype, not a full SPICE/electrical simulator.
    """
    nodes = set(graph.get("nodes", []))
    components = graph.get("components", [])
    warnings = []
    errors = []

    adjacency = defaultdict(list)
    normalized = []

    for comp in components:
        terminals = comp.get("terminals") or []
        ctype = (comp.get("type") or "unknown").lower()
        state = (comp.get("state") or "").lower()

        if len(terminals) != 2:
            if ctype not in ("unknown",):
                warnings.append(f"{comp.get('id','?')}: expected two terminals for this prototype; found {len(terminals)}.")
            continue

        a, b = terminals
        nodes.update([a, b])
        is_open_switch = ctype == "switch" and state == "open"
        is_uncertain_switch = ctype == "switch" and state not in ("open", "closed")
        is_source = ctype in SOURCE_TYPES

        normalized.append((comp, a, b, is_open_switch, is_uncertain_switch))
        if not is_open_switch and not is_uncertain_switch and not is_source:
            adjacency[a].append((b, comp))
            adjacency[b].append((a, comp))

    pos = graph.get("battery_positive_node")
    neg = graph.get("battery_negative_node")

    if not pos or not neg:
        return {
            "status": "uncertain",
            "checks": [],
            "warnings": warnings + ["Battery positive/negative terminals were not confidently identified."],
            "conclusion": "Cannot verify a complete circuit without known battery terminals."
        }

    # Find a path from battery positive to negative, avoiding open switches.
    def path_exists(start, target, required_component_id=None):
        q = deque([(start, False)])
        seen = {(start, False)}
        while q:
            node, used_required = q.popleft()
            if node == target and (required_component_id is None or used_required):
                return True
            for nxt, comp in adjacency[node]:
                new_used = used_required or comp.get("id") == required_component_id
                state = (nxt, new_used)
                if state not in seen:
                    seen.add(state)
                    q.append(state)
        return False

    uncertain_switches = [c.get("id") for c in components
                          if (c.get("type") or "").lower() == "switch"
                          and (c.get("state") or "").lower() not in ("open", "closed")]

    if uncertain_switches:
        return {
            "status": "uncertain",
            "checks": [{"name": "switch_state", "result": "uncertain", "details": uncertain_switches}],
            "warnings": warnings + ["At least one switch state is uncertain; circuit conclusion may change."],
            "conclusion": "The circuit cannot be fully verified until the uncertain switch state is resolved."
        }

    closed_path = path_exists(pos, neg)
    bulb_results = []
    for comp, a, b, is_open, is_uncertain in normalized:
        if (comp.get("type") or "").lower() == "bulb":
            bulb_results.append({
                "component": comp.get("id"),
                "has_complete_source_path_through_bulb": path_exists(pos, neg, comp.get("id"))
            })

    if closed_path:
        conclusion = "A conducting path between the battery terminals is present in the extracted graph."
    else:
        conclusion = "No conducting path between the battery terminals was found in the extracted graph."

    if not closed_path and any(r["has_complete_source_path_through_bulb"] for r in bulb_results):
        errors.append("Internal consistency issue in path checks.")

    return {
        "status": "verified_with_assumptions" if not warnings else "partially_verified",
        "checks": [
            {"name": "battery_terminal_path", "result": "closed_path" if closed_path else "no_complete_path",
             "details": "Path search excludes switches marked open."},
            {"name": "bulb_paths", "result": bulb_results}
        ],
        "warnings": warnings + errors,
        "conclusion": conclusion,
        "important_limitation": "This verifies basic graph connectivity only. It does not calculate current, voltage, resistance, or guarantee a bulb's brightness."
    }
