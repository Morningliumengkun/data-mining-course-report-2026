"""Scripted Chat Completions responses for train smoke tests only."""
import json
import re


def simulate(messages, allow_tools):
    task = json.loads(messages[1]["content"])
    question = task["question"]
    # Each simulated response issues one tool call, as a model server would.
    history = {}
    for request, reply in zip(messages[2::2], messages[3::2]):
        fn = request["tool_calls"][0]["function"]
        args = json.loads(fn["arguments"])
        history[args.get("metric", fn["name"])] = json.loads(reply["content"])

    def call(name, **args):
        fn = {"name": name, "arguments": json.dumps(args)}
        action = {"id": f"call_{len(history)}", "type": "function", "function": fn}
        return {"role": "assistant", "content": None, "tool_calls": [action]}, {}

    margin = re.search(r"profitab|margins?", question, re.I)
    query, section = question, None
    text = ""
    if margin or re.search(r"\brevenues?\b", question, re.I):
        section = "7"
        query = ("operating expenses net income operations primarily results" if margin
                 else "revenue growth customers consumption increased")
        if "find_metrics" not in history:
            return call("find_metrics", query="revenue")
        tags = history["find_metrics"]
        if tags and tags[0] not in history:
            return call("get_facts", metric=tags[0], years=3)
        revenue = history.get(tags[0], []) if tags else []
        if len(revenue) >= 2:
            current, prior = revenue[:2]
            end = current["end_date"]
            if margin and "OperatingIncomeLoss" not in history:
                return call("get_facts", metric="OperatingIncomeLoss", years=3)
            profits = {r["end_date"]: r["fact_value"] for r in history.get("OperatingIncomeLoss", [])}
            if "calculate" not in history:
                if not margin:
                    return call("calculate", operation="growth", a=current["fact_value"], b=prior["fact_value"])
                if end in profits:
                    return call("calculate", operation="ratio", a=profits[end], b=current["fact_value"])
            if "value" in history.get("calculate", {}):
                label = "Operating margin" if margin else "Revenue growth"
                text = f"{label} at {end}: {history['calculate']['value']:.2f}%. "
    elif re.search(r"risk", question, re.I):
        section = "7A" if re.search("market|interest", question, re.I) else "1A"
    elif re.search(r"strateg|technolog", question, re.I):
        section, query = "1", question + " innovation products platform"

    if "search_filing" not in history and allow_tools:
        year = int(task["reports"][0].split("-")[-1][:4])
        return call("search_filing", query=query, year=year, section=section)
    matches = history.get("search_filing", [])
    if matches:
        first = matches[0]
        text += f"{first['file']} (chunk {first['chunk']}): " + first["text"][:320]
    return {"role": "assistant", "content": "[OFFLINE SMOKE] " + (text or "No match.")}, {}
