"""Select bounded, attributable evidence from the current live session."""
import re

from homeplan_agent.runtime.human_dialogue import ask_human


class TurnDialogue:
    def __init__(self, transport):
        self.transport = transport
        self.exchanges = []

    def __getattr__(self, name):
        return getattr(self.transport, name)

    def ask(self, question, choices, detail=""):
        return self.ask_request(question, choices, detail=detail, interaction_type="generic")

    def ask_request(self, question, choices, *, detail="", interaction_type, **metadata):
        reply = ask_human(self.transport, question, choices, detail=detail,
                          interaction_type=interaction_type, **metadata)
        answer = choices.get(reply.value, reply.value) if reply.kind == "choice" else reply.value
        self.exchanges.append({"question": question[:320], "reply": (answer or "")[:320],
                               "kind": reply.kind, "type": interaction_type})
        return reply


def select_turns(command, records):
    """Keep recent dialogue, explicit turn references and relevant older evidence."""
    if len(records) <= 8:
        return records
    digits = "零一二三四五六七八九"
    def ordinal(value):
        if value.isdecimal():
            return int(value)
        if "十" in value:
            tens, _, units = value.partition("十")
            return (digits.find(tens) if tens else 1) * 10 + (digits.find(units) if units else 0)
        return digits.find(value)
    numbers = {ordinal(n) for n in re.findall(r"第\s*([0-9零一二三四五六七八九十]+)\s*[轮次条]", command)}
    def terms(value):
        han = re.findall(r"[\u4e00-\u9fff]+", value)
        return set(re.findall(r"[a-z0-9_|.+-]+", value.lower())) | {
            word[i:i+2] for word in han for i in range(len(word)-1)}
    query = terms(command)
    older = records[:-4]
    def rank(row):
        evidence = " ".join(str(row.get(k) or "") for k in
                            ("request","effective_request","qa_answer","objects","exchanges"))
        return len(terms(evidence) & query), row["turn"]
    selected = {row["turn"] for row in sorted(older, key=rank, reverse=True)[:2]}
    physical = next((row for row in reversed(older) if (row.get("objects") or {}).get("source_object")), None)
    if physical:
        selected.add(physical["turn"])
    selected.update(row["turn"] for row in records[-4:])
    selected.update(sorted(numbers)[:8])
    return [row for row in records if row["turn"] in selected]
