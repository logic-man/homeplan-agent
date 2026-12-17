from homeplan_agent.memory import MemoryManager
from homeplan_agent.runtime.plan_confirmation import disposal_conflict
from homeplan_agent.runtime.task_session import turn_record
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode
from homeplan_agent.schemas.llm_agent_outputs import ObjectState
from homeplan_agent.schemas.preference_schema import PreferenceRule


def test_scene_interpreter_accepts_legacy_liquid_states():
    for value, expected in [(False, False), ("no", False), ("yes", True), ("unknown", None), ("water", True)]:
        state = ObjectState(object_id="container", contains_liquid=value)
        assert state.contains_liquid is expected
        if value == "water":
            assert state.fill_liquid == "water"


def test_liquid_guard_checks_identity_and_current_contents():
    obj = SceneNode(node_id="c", name="容器", node_type="object",
                    properties={"contains_liquid": True, "fill_liquid": "water"})
    graph = HomeSceneGraph(scene_id="kitchen", nodes=[obj])
    condition = [{"object_id": "c", "liquid": "water"}]
    assert not disposal_conflict(condition, graph)
    obj.properties["fill_liquid"] = "coffee"
    assert "咖啡" in disposal_conflict(condition, graph)
    assert disposal_conflict([{"object_id": "missing", "liquid": "water"}], graph)


def test_unassessed_turn_does_not_claim_progress():
    record = turn_record(1, "清洁", {"status": "HALT_FOR_HUMAN"}, "暂停")
    assert record["physical_goal_verified"] is None
    assert record["observed_progress"] == {"assessed": False, "verified": [], "unmet": []}


def test_temporary_and_other_scene_preferences_do_not_supersede_original(tmp_path):
    memory = MemoryManager(storage_path=str(tmp_path/"profile.json"))
    rule = PreferenceRule(rule_id="a", user_id="resident", scene_id="home1",
                          preference_value={"target_receptacle": "upper"})
    memory.upsert_preference_rule(rule)
    for rule_id, scope, task, scene in [("b", "task_temporary", "t1", "home1"),
                                        ("c", "task_temporary", "t2", "home1"),
                                        ("d", "long_term", "", "home2")]:
        other = rule.model_copy(update={"rule_id":rule_id, "scope":scope, "task_id":task, "scene_id":scene,
                                        "preference_value":{"target_receptacle":"lower"}})
        assert memory.upsert_preference_rule(other)[0] == "added"
    memory.save()
    reopened = MemoryManager(storage_path=str(tmp_path/"profile.json"))
    assert {r.rule_id for r in reopened.get_user_rules("resident")} == {"a","b","c","d"}

def test_incomplete_spatial_hints_do_not_erase_valid_facts_or_other_errors():
    import pytest
    from pydantic import ValidationError
    from homeplan_agent.llm_agents.scene_interpreter import omit_unbound_spatial_hints
    from homeplan_agent.schemas.llm_agent_outputs import SceneInterpreterOutput

    data = {"spatial_relationships": [{"source_id":"a","target_id":None},
                                       {"source_id":"a","target_id":"b","relation":"on"}],
            "task_constraints":[{"description":"保持对象不动","requires_human":True}]}
    cleaned = SceneInterpreterOutput.model_validate(omit_unbound_spatial_hints(data))
    assert [r.target_id for r in cleaned.spatial_relationships] == ["b"]
    assert cleaned.task_constraints[0].requires_human and cleaned.ambiguity_notes
    with pytest.raises(ValidationError):
        SceneInterpreterOutput.model_validate(omit_unbound_spatial_hints({**data,"object_states":[{}]}))

def test_category_prefixed_id_requires_a_unique_exact_instance_suffix():
    import pytest
    from homeplan_agent.llm_agents.object_grounder import LLMObjectGrounderAgent
    from homeplan_agent.schemas.llm_agent_outputs import GroundedObject, ObjectGroundingOutput

    node = SceneNode(node_id="Parent|1|2|sub", name="display", node_type="object", properties={"category":"Subtype"})
    graph = HomeSceneGraph(scene_id="test", nodes=[node])
    def bind(reference):
        result = ObjectGroundingOutput(selected_source=GroundedObject(object_id=reference, name="display"))
        LLMObjectGrounderAgent._bind_references(result, graph)
        return result.selected_source.object_id
    assert bind("Subtype|1|2|sub") == node.node_id
    with pytest.raises(ValueError):
        bind("Subtype|1|3|sub")
    graph.nodes.append(node.model_copy(update={"node_id":"OtherParent|1|2|sub"}))
    with pytest.raises(ValueError):
        bind("Subtype|1|2|sub")
