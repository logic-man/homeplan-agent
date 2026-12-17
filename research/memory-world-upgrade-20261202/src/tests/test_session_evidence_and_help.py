from types import SimpleNamespace

from homeplan_agent.runtime.human_dialogue import HumanReply, compatible_objects, recover_planning
from homeplan_agent.runtime.session_context import TurnDialogue, select_turns


def test_old_turn_selection_keeps_ordinal_and_relevant_turn():
    history = [{"turn": i, "request": ("餐桌工单编号" if i == 9 else "关门"),
                "objects": {"source_object": "fork"} if i == 4 else {}} for i in range(1, 21)]
    selected = [x["turn"] for x in select_turns("第二轮说了什么？餐桌工单编号是什么？", history)]
    assert {2, 4, 9, 17, 18, 19, 20}.issubset(selected)
    assert selected == sorted(set(selected)) and len(selected) < len(history)


def test_history_keeps_human_choice_as_historical_evidence():
    class Transport:
        def ask(self, question, choices, detail=""):
            return HumanReply("choice", "b")
    wrapper = TurnDialogue(Transport())
    reply = wrapper.ask_request("选哪一个？", {"a": "台面", "b": "柜子"}, interaction_type="clarification")
    assert reply.value == "b"
    assert wrapper.exchanges == [{"question":"选哪一个？","reply":"柜子","kind":"choice","type":"clarification"}]


def test_capability_candidates_require_observed_property_and_intact_object():
    def node(name,cap,visible=False,broken=False):
        return SimpleNamespace(node_id=name,node_type="object",properties=dict(openable=cap,visible=visible,broken=broken))
    graph=SimpleNamespace(nodes=[node("first", True, True),node("broken",True,True,True),node("unknown",None),
                                 node("excluded",True),node("second",True)])
    assert compatible_objects(graph,"excluded","openable")==["first","second"]


def test_live_hard_block_includes_options_and_never_retries_a_stop():
    caught={}
    class Transport:
        def ask_request(self, question, choices, **metadata):
            caught.update(metadata)
            return HumanReply("choice","stop")
    blocked=dict(status="HALT_FOR_HUMAN",halt_reason="unsupported_object_capability",
                 blocked_object_id="target",compatible_objects=["alternative"],human_request={"question":"不能开合"})
    def unexpected(_):
        raise AssertionError("A cancellation cannot authorize execution")
    result=recover_planning(Transport(),blocked,unexpected)
    assert caught["priority"]==1 and caught["compatible_objects"]==["alternative"]
    assert "target" in caught["detail"] and "alternative" in caught["detail"]
    assert result["halt_reason"]==blocked["halt_reason"] and result["human_request"] is None


def test_already_declined_permission_is_final():
    result=dict(status="HALT_FOR_HUMAN",halt_reason="high_risk_not_approved")
    assert recover_planning(object(),result,None) is result
