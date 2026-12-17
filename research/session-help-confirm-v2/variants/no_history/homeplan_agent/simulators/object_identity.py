"""Exact lineage binding for native Egg -> EggCracked object transformations."""


def resolve_cracked_egg(original_id: str, objects: list[dict]) -> str:
    candidates = [
        o["objectId"]
        for o in objects
        if o.get("objectType") == "EggCracked"
        and (
            o["objectId"] == original_id
            or o["objectId"].startswith(original_id + "|EggCracked_")
        )
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one exact EggCracked descendant of {original_id}, got {candidates}."
        )
    return candidates[0]
