"""Validate skill sequences against scene-derived PDDL, using real state transitions.

The adapter translates facts and arguments; action semantics live in the domain.
Backend errors and unknown actions fail closed. Geometry remains with AI2-THOR.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any
from homeplan_agent.runtime.io_utils import save_json
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.schemas.task_graph import TaskGraph


class TranslationError(ValueError):
    def __init__(self, message: str, step_id: str | None = None):
        super().__init__(message)
        self.step_id = step_id


class PDDLPlanValidator:
    ATTRIBUTES = {
        "contains_liquid": "liquid",
        "opened": "opened",
        "toggled": "toggled",
        "dirty": "dirty",
        "broken": "broken",
        "visible": "visible",
        "reachable": "reachable",
    }
    ACTIONS = {
        "navigate": ("target",),
        "approach": ("object_id",),
        "grasp": ("object_id",),
        "clean_object": ("object_id",),
        "fill_with_water": ("object_id",),
        "empty_liquid": ("object_id",),
        "place": ("object_id", "target"),
        "open": ("object_id",),
        "close": ("object_id",),
        "inspect_object": ("object_id", "attribute"),
        "scan_area": ("target",),
        "detect_object": ("object_id",),
        "wait": (),
        "crack_egg": ("object_id", "target"),
        "toggle_on": ("object_id", "target"),
        "toggle_off": ("object_id", "target"),
        "wait_until_cooked": ("object_id", "target", "heat_source"),
    }

    def _domain_text(self) -> str:
        return (
            Path(__file__).resolve().parents[1] / "pddl/ai2thor-domain.pddl"
        ).read_text(encoding="utf-8")

    def validate_task_graph(
        self,
        task_graph: TaskGraph,
        scene_graph: HomeSceneGraph,
        skill_library: dict | None = None,
        safety_rules: list | None = None,
        goal_conditions: list[dict] | None = None,
        artifact_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        report: dict[str, Any] = {
            "backend": "pddl",
            "success": False,
            "status": "HALT_FOR_HUMAN",
            "errors": [],
            "warnings": [
                {
                    "type": "abstraction_limit",
                    "message": "Navigation/visibility use a high-level macro-action abstraction; "
                    "collision, continuous reachability and sensing outcomes require AI2-THOR execution.",
                }
            ],
            "goal_checked": goal_conditions is not None,
            "scene_id": scene_graph.scene_id if scene_graph else None,
        }
        for rule in safety_rules or []:
            if rule.condition_type not in (
                "dangerous_category",
                "liquid_check",
                "privacy",
            ):
                report["warnings"].append(
                    {"type": "unmodelled_policy", "message": rule.condition_type}
                )
        try:
            domain = self._domain_text()
            problem, plan, mapping, bound_graph = self._translate(
                task_graph,
                scene_graph,
                skill_library,
                safety_rules or [],
                goal_conditions,
                report["warnings"],
            )
            report["pddl"] = {
                "domain": domain,
                "problem": problem,
                "plan": plan,
                "object_mapping": mapping,
            }
            report["bound_task_graph"] = bound_graph
            if artifact_dir is not None:
                destination = Path(artifact_dir)
                destination.mkdir(parents=True, exist_ok=True)
                for filename, text in [
                    ("domain.pddl", domain),
                    ("problem.pddl", problem),
                    ("plan.pddl", plan),
                ]:
                    (destination / filename).write_text(text, encoding="utf-8")
                save_json(mapping, destination / "objects.json")
                report["artifact_dir"] = str(destination)
            from unified_planning.io import PDDLReader
            from unified_planning.engines import SequentialPlanValidator
            from unified_planning.engines.results import ValidationResultStatus

            reader = PDDLReader()
            parsed_problem = reader.parse_problem_string(domain, problem)
            parsed_plan = reader.parse_plan_string(parsed_problem, plan)
            with SequentialPlanValidator() as validator:
                result = validator.validate(parsed_problem, parsed_plan)
            report["engine_status"] = result.status.name
            report["validated_steps"] = max(0, len(result.trace or []) - 1)
            if result.status == ValidationResultStatus.VALID:
                report.update(success=True, status="SUCCESS")
            else:
                reason = getattr(result.reason, "name", "")
                message = "\n".join(
                    entry.message for entry in (result.log_messages or [])
                ) or str(result)
                index = report["validated_steps"]
                step = (
                    task_graph.steps[index] if index < len(task_graph.steps) else None
                )
                report["status"] = (
                    "HALT_FOR_HUMAN"
                    if any(p in message for p in ("hazardous", "restricted"))
                    else "RETRY"
                )
                report["errors"] = [
                    {
                        "type": "pddl_goal_not_reached"
                        if reason == "UNSATISFIED_GOALS"
                        else "pddl_precondition_failed",
                        "step_id": step.step_id
                        if step and reason != "UNSATISFIED_GOALS"
                        else None,
                        "message": message,
                        "reason": reason,
                    }
                ]
        except TranslationError as exc:
            report["errors"] = [
                {
                    "type": "pddl_translation_error",
                    "step_id": exc.step_id,
                    "message": str(exc),
                }
            ]
            report["status"] = "RETRY"
        except Exception as exc:
            report["errors"] = [
                {
                    "type": "pddl_backend_error",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            ]
        return report

    def _translate(self, task_graph, graph, skills, rules, goals, warnings):
        if graph is None or not graph.nodes:
            raise TranslationError("A non-empty AI2-THOR scene graph is required.")
        if not task_graph.steps:
            raise TranslationError("An empty skill sequence cannot be validated.")
        items = [
            n
            for n in graph.nodes
            if n.node_type not in ("robot", "home", "human", "pet")
        ]
        nodes = {n.node_id: n for n in items}
        if len(nodes) != len(items):
            raise TranslationError("Duplicate scene object IDs.")
        symbols = {
            identifier: f"o{i:04d}" for i, identifier in enumerate(sorted(nodes))
        }
        mapping = {symbol: identifier for identifier, symbol in symbols.items()}

        parents = {identifier: set() for identifier in nodes}
        for edge in graph.edges:
            child, parent = (
                (edge.target, edge.source)
                if edge.relation == "contains"
                else (edge.source, edge.target)
            )
            if (
                edge.relation in ("inside", "on", "contains", "located_in")
                and child in nodes
                and parent in nodes
            ):
                parents[child].add(parent)
        for identifier, node in nodes.items():
            parents[identifier].update(
                p for p in node.properties.get("parent_receptacles", []) if p in nodes
            )
        changed = True
        while changed:
            changed = False
            for identifier in parents:
                expanded = (
                    set().union(*(parents[p] for p in parents[identifier]))
                    if parents[identifier]
                    else set()
                )
                if not expanded.issubset(parents[identifier]):
                    parents[identifier].update(expanded)
                    changed = True
        cyclic = {identifier for identifier, ancestors in parents.items() if identifier in ancestors}
        uncertain = {identifier for identifier, ancestors in parents.items() if cyclic.intersection(ancestors)}
        if uncertain:
            # Keep the observed attributes, but do not infer any spatial relation through a cycle.
            warnings.append({"type": "ambiguous_containment", "object_ids": sorted(uncertain),
                             "message": "Objects with cyclic containment cannot be referenced by this plan."})
            for identifier in uncertain:
                parents[identifier].clear()

        def resolve(value, step_id=None):
            if not isinstance(value, str) or not value:
                raise TranslationError(
                    "Object references must be non-empty strings.", step_id
                )
            if value not in symbols:
                candidates = [
                    identifier
                    for identifier, node in nodes.items()
                    if value.casefold()
                    in {a.casefold() for a in [node.name, *node.aliases] if a}
                ]
                if len(candidates) != 1:
                    raise TranslationError(
                        f"Unknown or ambiguous object reference: {value!r}", step_id
                    )
                value = candidates[0]
            if value in uncertain:
                raise TranslationError(f"Containment cycle affects required object: {value}", step_id)
            return symbols[value]


        hazardous, liquid_categories = set(), set()
        privacy_enabled = False
        for rule in rules:
            categories = {c.casefold() for c in rule.dangerous_categories}
            if rule.condition_type == "dangerous_category":
                hazardous.update(categories)
            elif rule.condition_type == "liquid_check":
                liquid_categories.update(categories)
            elif rule.condition_type == "privacy":
                privacy_enabled = True
        facts = set()
        for identifier, node in nodes.items():
            symbol, props = symbols[identifier], node.properties
            if (
                node.node_type in ("room", "region")
                or props.get("position")
                or props.get("visible")
                or graph.get_edges(relation="reachable", target=identifier)
            ):
                facts.add(f"(locatable {symbol})")
            for prop in (
                "visible",
                "pickupable",
                "receptacle",
                "openable",
                "opened",
                "broken",
                "toggled",
                "cookable",
                "cooked",
            ):
                if props.get(prop) is True:
                    facts.add(f"({prop} {symbol})")
            if props.get("dirtyable") is True:
                facts.add(f"(dirtyable {symbol})")
                if props.get("dirty") is False:
                    facts.add(f"(clean {symbol})")
            if props.get("can_fill_with_liquid") is True:
                facts.add(f"(fillable {symbol})")
                if props.get("contains_liquid") is False:
                    facts.add(f"(liquid-empty {symbol})")
                elif props.get("contains_liquid") is True and props.get("fill_liquid") == "water":
                    facts.add(f"(water-filled {symbol})")
            category = str(props.get("category", "")).casefold()
            if category in ("egg", "eggcracked"):
                facts.add(f"(egg {symbol})")
            if category == "eggcracked":
                facts.add(f"(cracked {symbol})")
            if category == "pan":
                facts.add(f"(pan {symbol})")
            if category in ("pan", "pot", "kettle"):
                facts.add(f"(cookware {symbol})")
            if category == "stoveburner":
                facts.add(f"(burner {symbol})")
            if category == "stoveknob":
                if not isinstance(props.get("toggled"), bool):
                    raise TranslationError(
                        f"Unknown observed stove-knob state: {identifier}"
                    )
                facts.add(f"(knob {symbol})")
                for controlled in props.get("controlled_objects", []):
                    if controlled in symbols:
                        facts.add(f"(controls {symbol} {symbols[controlled]})")
                        if props.get("toggled") is True:
                            facts.add(f"(burner-on {symbols[controlled]})")
            if category in hazardous:
                facts.add(f"(hazardous {symbol})")
            if (category in liquid_categories or props.get("can_fill_with_liquid") or props.get("contains_liquid") == "unknown") and not isinstance(
                props.get("contains_liquid"), bool
            ):
                facts.add(f"(needs-inspection {symbol})")
            if "inspected_contains_liquid" in props:
                facts.add(f"(inspected {symbol} attr-liquid)")
            if privacy_enabled and any(
                nodes[p].properties.get("privacy_level") == "private"
                for p in {identifier, *parents[identifier]}
            ):
                facts.add(f"(restricted {symbol})")
            for parent in parents[identifier]:
                if nodes[parent].node_type not in ("room", "region"):
                    facts.add(f"(inside {symbol} {symbols[parent]})")

        robots = graph.find_nodes_by_type("robot")
        if len(robots) != 1 or "holding" not in robots[0].properties:
            raise TranslationError(
                "Exactly one robot with an explicit holding state is required."
            )
        robot = robots[0]
        held = robot.properties["holding"]
        picked = {
            identifier
            for identifier, node in nodes.items()
            if node.properties.get("held") is True
        }
        if held:
            held_symbol = resolve(held)
            if held not in nodes or (picked and picked != {held}):
                raise TranslationError(
                    "Inconsistent robot inventory in scene metadata."
                )
            facts.add(f"(holding {held_symbol})")
            facts = {f for f in facts if not f.startswith(f"(inside {held_symbol} ")}
        elif picked:
            raise TranslationError(
                "Object held flags conflict with robot holding state."
            )
        else:
            facts.add("(handempty)")
        for edge in graph.get_edges(source=robot.node_id, relation="reachable"):
            if edge.target in symbols:
                facts.add(f"(near {symbols[edge.target]})")

        lines = []
        bound_steps = []
        for step in task_graph.steps:
            if step.skill not in self.ACTIONS:
                raise TranslationError(
                    f"No PDDL model for skill {step.skill!r}; human/unmodelled actions require intervention.",
                    step.step_id,
                )
            if skills is not None and step.skill not in skills:
                raise TranslationError(
                    f"Skill {step.skill!r} is absent from the skill library.",
                    step.step_id,
                )
            required = set(self.ACTIONS[step.skill])
            if skills is not None:
                required.update(skills[step.skill].required_args)
            if any(key not in step.args for key in required):
                raise TranslationError(
                    f"Missing skill arguments: {sorted(required - step.args.keys())}",
                    step.step_id,
                )
            params = []
            for key in self.ACTIONS[step.skill]:
                value = step.args[key]
                if key == "attribute":
                    if value not in self.ATTRIBUTES:
                        raise TranslationError(
                            f"No PDDL model for attribute {value!r}", step.step_id
                        )
                    params.append("attr-" + self.ATTRIBUTES[value])
                else:
                    params.append(resolve(value, step.step_id))
            bound_step = step.model_dump()
            for key, param in zip(self.ACTIONS[step.skill], params):
                if key != "attribute":
                    bound_step["args"][key] = mapping[param]
            bound_steps.append(bound_step)
            action = (
                "navigate" if step.skill == "approach" else step.skill.replace("_", "-")
            )
            lines.append(f"({action}{' ' if params else ''}{' '.join(params)})")

        goal_terms = []
        for goal in goals or []:
            pred = goal.get("predicate")
            obj = goal.get("object", goal.get("object_id"))
            if pred == "object_at_target":
                goal_terms.append(
                    f"(inside {resolve(obj)} {resolve(goal.get('target'))})"
                )
            elif pred in {"keep_in_place", "keep_off"}:
                resolve(obj)
                from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker
                if not GraphGoalChecker(graph).check_goal_conditions([goal])["task_success"]:
                    raise TranslationError(f"Required initial state is no longer observed: {pred} {obj}")
                for step in bound_steps:
                    args = step["args"]
                    if pred == "keep_in_place":
                        moved = args.get("object_id")
                        violates = (step["skill"] in {"grasp", "place", "crack_egg"}
                                    and (moved == obj or moved in parents.get(obj, ())))
                    else:
                        violates = step["skill"] == "toggle_on" and obj in (args.get("object_id"), args.get("target"))
                    if violates:
                        raise TranslationError(f"Action violates user requirement {pred}: {obj}", step["step_id"])
            elif pred in {"object_clean", "object_empty_liquid", "object_filled_water"}:
                fluent = {"object_clean": "clean", "object_empty_liquid": "liquid-empty",
                          "object_filled_water": "water-filled"}[pred]
                goal_terms.append(f"({fluent} {resolve(obj)})")
            elif pred == "object_cooked":
                goal_terms.append(f"(cooked {resolve(obj)})")
            elif pred == "all_burners_off":
                goal_terms.append("(forall (?b - item) (not (burner-on ?b)))")
            elif pred == "not_holding":
                goal_terms.append("(handempty)")
            elif pred in (
                "object_opened",
                "object_closed",
                "object_detected",
                "object_visible",
            ):
                fluent = {
                    "object_opened": "opened",
                    "object_closed": "opened",
                    "object_detected": "detected",
                    "object_visible": "visible",
                }[pred]
                term = f"({fluent} {resolve(obj)})"
                goal_terms.append(f"(not {term})" if pred == "object_closed" else term)
            else:
                raise TranslationError(f"Unsupported goal predicate: {pred!r}")
        problem = (
            "(define (problem homeplan-scene) (:domain homeplan-ai2thor)\n"
            f" (:objects {' '.join(symbols.values())} - item)\n"
            f" (:init {' '.join(sorted(facts))})\n"
            f" (:goal (and {' '.join(goal_terms)})))\n"
        )
        bound_graph = task_graph.model_dump()
        bound_graph["steps"] = bound_steps
        return problem, "\n".join(lines) + "\n", mapping, bound_graph
