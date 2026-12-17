"""Match command arguments against the current scene inventory."""
from __future__ import annotations

import re

from homeplan_agent.schemas.home_scene import HomeObject, HomeScene


def transfer_arguments(command: str) -> tuple[str, str]:
    """Separate roles before matching, including when both items are movable containers."""
    parts = re.split(r"放置到|放置在|移动到|放进|放入|放到|放在|移至|移到|搬到|拿到|送到|置于", command, maxsplit=1)
    if len(parts) == 2 and parts[0].strip():
        return parts[0], parts[1]
    return command, ""


def mention_score(query: str, identifier: str, labels) -> tuple[int, int]:
    text = query.strip().casefold()
    if not text:
        return (0, 0)
    key = identifier.casefold()
    if key and re.search(r"(?<![a-z0-9_])" + re.escape(key) + r"(?![a-z0-9_])", text):
        return (3, len(key))
    matches = [label.casefold() for label in labels if label and label.strip()
               and label.casefold() in text]
    if not matches:
        return (0, 0)
    longest = max(matches, key=len)
    return (2 if text == longest else 1, len(longest))


def resolve_object(query: str, scene: HomeScene, candidates: list[HomeObject] | None = None) -> HomeObject | None:
    objects = scene.get_all_objects() if candidates is None else candidates
    scores = [(mention_score(query, o.object_id, [o.name, *o.aliases, o.category]), o) for o in objects]
    best = max((score for score, _ in scores), default=(0, 0))
    matches = [o for score, o in scores if score == best and score[0]]
    return matches[0] if len(matches) == 1 else None
