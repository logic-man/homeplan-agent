from __future__ import annotations

import json
from typing import Any

from homeplan_agent.llm.base_client import BaseLLMClient
from homeplan_agent.llm.json_utils import parse_llm_json


class MockLLMClient(BaseLLMClient):
    """Mock LLM client that returns rule-based responses for testing.

    Maps prompt context patterns to predefined JSON outputs so that
    LLM-driven agents can be tested without a real API connection.
    """

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 2000,
        **kwargs,
    ) -> str:
        # Extract the last user message
        user_msg = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_msg = m.get("content", "")
                break

        # Dispatch based on agent type embedded in the message
        result = self._dispatch(user_msg)
        return json.dumps(result, ensure_ascii=False)

    def chat_with_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2000,
        **kwargs,
    ) -> dict[str, Any]:
        raw = self.chat(messages, temperature=temperature, max_tokens=max_tokens, **kwargs)
        return parse_llm_json(raw)

    def _dispatch(self, content: str) -> dict[str, Any]:
        if "[agent=router]" in content:
            return self._mock_router(content)
        def section(label):
            return content.split("## " + label + "\n", 1)[1].split("\n## ", 1)[0].strip()

        if content.startswith("[agent=affordance]"):
            from homeplan_agent.agents.affordance_agent import AffordanceAgent
            from homeplan_agent.schemas.home_scene import HomeScene
            scene = HomeScene.model_validate_json(section("当前场景"))
            msg = AffordanceAgent().run(section("用户指令"), section("任务类型"), scene)
            return {"source_object": msg.output_payload.get("source_object") or msg.output_payload.get("search_target"),
                    "target_object": msg.output_payload.get("target_object"),
                    "requires_human": msg.status != "SUCCESS", "human_question": msg.current_context}

        if content.startswith("[agent=planner]"):
            from homeplan_agent.agents.planner_agent import PlannerAgent
            plan = PlannerAgent().run(section("用户指令"), section("任务类型"), section("风险等级"),
                                      json.loads(section("技能库")), json.loads(section("可供性分析")))
            return plan.output_payload["task_graph"]

        if content.startswith("[agent=scene_interpreter]"):
            sub = json.loads(content.splitlines()[-1])
            candidates = sub["source_candidates"] + sub["target_candidates"]
            return {"spatial_relationships": [{"source_id": e["source"], "target_id": e["target"],
                                              "relation": e["relation"]} for e in sub["relevant_edges"]],
                    "object_states": [{"object_id": n["node_id"], "state_summary": n["name"]} for n in candidates],
                    "task_constraints": [{"constraint_type": "safety", "description": n["name"]}
                                         for n in sub["safety_nodes"]]}

        if content.startswith("[agent=object_grounder]"):
            from homeplan_agent.runtime.object_resolver import mention_score, transfer_arguments
            catalog = json.loads(section("场景可交互物体完整列表"))
            nodes = [n for group in catalog.values() if isinstance(group, list) for n in group]
            source, target = transfer_arguments(section("用户指令"))
            def match(query, capability):
                return next((n for n in nodes if n[capability] and
                             mention_score(query, n["object_id"], [n["name"], *n["aliases"]])[0]), None)
            return {"selected_source": match(source, "pickupable"), "selected_target": match(target, "receptacle")}
        if content.startswith("[agent=scene_qa]"):
            return {"answer": section("场景信息")}
        if content.startswith("[agent=plan_repair]"):
            return {"success": False, "status": "HALT_FOR_HUMAN"}
        if "[agent=safety_verifier]" in content:
            return self._mock_safety_verifier(content)
        if "[agent=human]" in content:
            return self._mock_human(content)
        if "[agent=execution_monitor]" in content:
            return self._mock_execution_monitor(content)
        # Default fallback
        return {"status": "SUCCESS", "confidence": 0.8, "reasoning": "mock fallback"}

    def _mock_router(self, content: str) -> dict[str, Any]:
        # Check dangerous keywords first
        if any(kw in content for kw in ["刀", "火", "热水", "药", "化学品"]):
            return {
                "task_type": "unsafe_task",
                "risk_level": "high",
                "confidence": 0.9,
                "reasoning": "检测到高风险物体，需要人类确认。",
                "requires_human": True,
            }
        from homeplan_agent.runtime.object_resolver import transfer_arguments
        if transfer_arguments(content)[1] or "收起来" in content:
            return {
                "task_type": "pick_and_place",
                "risk_level": "medium",
                "confidence": 0.85,
                "reasoning": "检测到物体移动关键词，任务类型为 pick_and_place。",
                "requires_human": False,
            }
        if any(kw in content for kw in ["找", "看看有没有"]):
            return {
                "task_type": "search",
                "risk_level": "low",
                "confidence": 0.9,
                "reasoning": "检测到搜索关键词，任务类型为 search。",
                "requires_human": False,
            }
        if any(kw in content for kw in ["整理", "收拾", "清理"]):
            return {
                "task_type": "tidy_up",
                "risk_level": "low",
                "confidence": 0.8,
                "reasoning": "检测到整理关键词，任务类型为 tidy_up。",
                "requires_human": False,
            }
        if any(kw in content for kw in ["有什么", "有哪些", "几个", "多少", "在哪", "是什么", "描述", "能干什么", "怎么用"]):
            return {
                "task_type": "scene_qa",
                "risk_level": "low",
                "confidence": 0.9,
                "reasoning": "检测到纯查询关键词，任务类型为 scene_qa，无需执行物理操作。",
                "requires_human": False,
            }
        return {
            "task_type": "unknown",
            "risk_level": "low",
            "confidence": 0.5,
            "reasoning": "无法确定任务类型。",
            "requires_human": True,
        }

    def _mock_safety_verifier(self, content: str) -> dict[str, Any]:
        return {
            "status": "SUCCESS",
            "success": True,
            "confidence": 0.95,
            "errors": [],
            "warnings": [],
            "reasoning": "所有安全检查通过，无违规项。",
        }

    def _mock_human(self, content: str) -> dict[str, Any]:
        return {
            "status": "HALT_FOR_HUMAN",
            "confidence": 1.0,
            "question": "任务需要人类确认。",
            "options": ["允许", "不允许"],
            "reason": "系统无法自主完成。",
            "reasoning": "生成人工介入请求。",
        }

    def _mock_execution_monitor(self, content: str) -> dict[str, Any]:
        return {
            "status": "SUCCESS",
            "success": True,
            "confidence": 0.9,
            "failure_analysis": "",
            "recommended_recovery": [],
            "reasoning": "执行成功，无需恢复。",
        }
