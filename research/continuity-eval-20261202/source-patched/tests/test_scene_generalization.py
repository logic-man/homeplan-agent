"""Exercise user-facing planning with entirely different inventories."""
from pathlib import Path

import pytest

from mock_client import MockLLMClient
from homeplan_agent.llm_agents.affordance import LLMAffordanceAgent
from homeplan_agent.llm_agents.object_grounder import LLMObjectGrounderAgent
from homeplan_agent.llm_agents.base import ModelStageError
from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator
from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph

DATA = Path(__file__).resolve().parents[1] / "homeplan_agent/data"


def inventory(source_name, target_name, liquid=None):
    return HomeScene.model_validate({
        "home_id": "custom", "robot": {"robot_id": "R", "location": "zone-7"},
        "rooms": [{"room_id": "zone-7", "name": "工作间", "objects": [
            {"object_id": "D9", "name": target_name, "category": "platform", "location": "zone-7",
             "receptacle": True, "graspable": True},
            {"object_id": "S3", "name": "物件甲", "aliases": [source_name], "category": "custom-vessel",
             "location": "zone-7", "graspable": True, "receptacle": True, "contains_liquid": liquid},
        ]}]}
    )


def run(scene, command, tmp_path):
    path = tmp_path / "scene.json"
    path.write_text(scene.model_dump_json())
    return LLMHomePlanOrchestrator(MockLLMClient()).run(
        command, str(path), str(DATA / "skill_library.sample.json"), str(DATA / "safety_rules.sample.json"),
        execute_symbolic=True,
    )


@pytest.mark.parametrize(("source", "target", "liquid"), [
    ("量筒", "试样架", "unknown"), ("工牌", "分拣格", None), ("色卡", "蓝托盘", False)])
def test_transfer_with_unseen_names_and_two_movable_receptacles(tmp_path, source, target, liquid):
    result = run(inventory(source, target, liquid), f"把{source}放进{target}", tmp_path)
    assert result["status"] == "SUCCESS", result
    steps = result["task_graph"]["steps"]
    assert steps[-1]["args"] == {"object_id": "S3", "target": "D9"}
    assert ("inspect_object" in result["final_skill_sequence"]) == (liquid == "unknown")
    assert result["_execution_report"].goal_success


@pytest.mark.parametrize("ambiguous", [False, True])
def test_unresolved_reference_pauses(tmp_path, ambiguous):
    scene = inventory("色卡", "分拣格")
    if ambiguous:
        duplicate = scene.rooms[0].objects[-1].model_copy(update={"object_id": "S4"})
        scene.rooms[0].objects.append(duplicate)
    command = "把色卡放到分拣格" if ambiguous else "把色卡放到不存在的架子"
    result = run(scene, command, tmp_path)
    assert result["status"] == "HALT_FOR_HUMAN"
    assert not result.get("task_graph")


def test_search_and_question_use_current_location(tmp_path):
    scene = inventory("工牌", "分拣格")
    result = run(scene, "找工牌", tmp_path)
    assert result["status"] == "SUCCESS", result
    assert result["_execution_report"].goal_success
    assert result["task_graph"]["steps"][0]["args"]["target"] == "zone-7"
    assert "工作间" in run(scene, "工牌在哪里", tmp_path)["qa_answer"]


def test_model_receives_inventory_and_cannot_invent_identity_or_state():
    scene = inventory("色卡", "试样架")
    prompts = []

    class Client:
        def chat_with_json(self, messages, **kwargs):
            prompts.append(messages[-1]["content"])
            return {"source_object": {"object_id": "S3", "name": "wrong"},
                    "target_object": {"object_id": "missing", "name": "wrong"}}

    agent = LLMAffordanceAgent(Client())
    with pytest.raises(ModelStageError, match="场景外"):
        agent.run("把色卡放到试样架", "pick_and_place", scene, {"custom_skill": {}})
    assert len(prompts) == 1 and all(word in prompts[0] for word in ("zone-7", "色卡", "custom_skill"))


def test_graph_grounder_uses_live_aliases_properties_and_parent_direction():
    graph = HomeSceneGraph.from_home_scene(inventory("工牌", "分拣格"))
    graph.edges = []
    from homeplan_agent.scene_graph.scene_graph_schema import SceneEdge
    graph.edges.append(SceneEdge(source="S3", relation="inside", target="D9"))
    catalog = LLMObjectGrounderAgent._build_scene_catalog(graph)
    source = next(o for o in catalog["pickupable_objects"] if o["object_id"] == "S3")
    assert source["parent_receptacles"][0]["parent_id"] == "D9"
    agent = LLMObjectGrounderAgent(MockLLMClient())
    payload = agent.run(graph, "把工牌放到分拣格", "pick_and_place").output_payload
    assert not payload["needs_human"]
    assert payload["selected_source"]["object_id"] == "S3"
    assert payload["selected_target"]["object_id"] == "D9"

def test_final_state_uses_requested_destination_even_if_other_plan_is_executable(tmp_path):
    from homeplan_agent.executors.symbolic_executor import SymbolicExecutor

    scene = inventory("工牌", "分拣格")
    other = scene.rooms[0].objects[0].model_copy(update={"object_id": "D10", "name": "文件篮"})
    scene.rooms[0].objects.append(other)
    result = run(scene, "把工牌放到分拣格", tmp_path)
    for step in result["task_graph"]["steps"]:
        if step["args"].get("target") == "D9":
            step["args"]["target"] = "D10"
    report = SymbolicExecutor(scene).execute_plan(result)
    assert report.success and not report.goal_success


def test_access_order_uses_shared_closed_ancestors_only():
    from homeplan_agent.scene_graph.scene_graph_schema import SceneEdge, SceneNode

    graph = HomeSceneGraph.from_home_scene(inventory("工牌", "分拣格"))
    for key in ("inner", "outer"):
        graph.nodes.append(SceneNode(node_id=key, name=key, node_type="receptacle",
                                     properties={"openable": True, "opened": False}))
    graph.edges.extend([SceneEdge(source="inner", relation="inside", target="outer"),
                        SceneEdge(source="D9", relation="inside", target="inner")])
    assert [n.node_id for n in graph.closed_containers_for("D9")] == ["outer", "inner"]
    graph.get_node("outer").properties["opened"] = True
    assert [n.node_id for n in graph.closed_containers_for("D9")] == ["inner"]

def test_failed_simulator_action_still_provides_scene_metadata():
    from types import SimpleNamespace
    from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

    class FailedEvent:
        metadata = {"lastActionSuccess": False, "objects": [{"objectId": "S3"}]}

        def __bool__(self):
            return False

    cm = SimpleNamespace(controller=SimpleNamespace(last_event=FailedEvent()))
    assert AI2ThorControllerManager.get_metadata(cm)["objects"][0]["objectId"] == "S3"
