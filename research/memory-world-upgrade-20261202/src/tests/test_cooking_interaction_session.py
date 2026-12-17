from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from homeplan_agent.runtime.cooking_interaction_session import CookingInteractionSession


def session(tmp_path):
    s = CookingInteractionSession.__new__(CookingInteractionSession)
    s.output = tmp_path
    s.task_id = "episode"
    s.pending = {"request_id": "active"}
    s.pending_stage = "serving"
    s.mode = "plate"
    s.feedback = []
    s.bridge = SimpleNamespace(
        record_feedback=Mock(),
        context=Mock(return_value={"failure_patterns": ["observed failure"]}),
    )
    s.cooking = SimpleNamespace(memory_context={})
    s._serve = Mock(return_value={"status": "SUCCESS"})
    s._cook_and_continue = Mock()
    return s


def test_feedback_cannot_change_goal_without_permission(tmp_path):
    s = session(tmp_path)
    with pytest.raises(ValueError, match="explicit human permission"):
        s.resume(
            {
                "request_id": "active",
                "description": "use counter",
                "goal_revision": "counter",
            }
        )
    assert s.mode == "plate"
    s.bridge.record_feedback.assert_not_called()


def test_stale_feedback_cannot_resume(tmp_path):
    s = session(tmp_path)
    with pytest.raises(ValueError, match="request_id"):
        s.resume({"request_id": "old", "description": "retry"})
    assert s.pending is not None
    s._serve.assert_not_called()


def test_serving_resume_uses_actual_feedback_and_memory_without_recooking(tmp_path):
    s = session(tmp_path)
    s.resume(
        {
            "request_id": "active",
            "description": "This time use counter",
            "goal_revision": "counter",
            "allow_goal_change": True,
        }
    )
    assert s.mode == "counter"
    s._serve.assert_called_once()
    s._cook_and_continue.assert_not_called()
    s.bridge.record_feedback.assert_called_once_with(
        "episode", "This time use counter", "current_task", stage="serving"
    )
    assert s.cooking.memory_context["memory"]["failure_patterns"]


def test_serving_selection_failure_stays_in_serving_stage(tmp_path):
    s = session(tmp_path)
    s._serve = CookingInteractionSession._serve.__get__(s)
    s.plate_id = None
    s._select_serving_objects = Mock(side_effect=ValueError("No empty plate"))
    s.manager = SimpleNamespace(scene="FloorPlan1")
    s._request_human = Mock(return_value={"status": "HALT_FOR_HUMAN"})
    s._serve()
    assert s._request_human.call_args.args[1] == "serving"
    s._cook_and_continue.assert_not_called()


def test_planner_projection_keeps_identity_and_state_without_render_geometry():
    import json

    node = SimpleNamespace(
        node_id="egg-current",
        properties={
            "category": "EggCracked",
            "cooked": True,
            "parent_receptacles": ["pan-current"],
            "position": {"x": 0, "y": 1, "z": 0},
            "axisAlignedBoundingBox": {"corners": ["x" * 50000]},
        },
    )
    projected = CookingInteractionSession._planning_node(node)
    assert projected["node_id"] == "egg-current"
    assert projected["properties"]["parent_receptacles"] == ["pan-current"]
    assert projected["properties"]["cooked"] is True
    assert len(json.dumps(projected)) < 500
