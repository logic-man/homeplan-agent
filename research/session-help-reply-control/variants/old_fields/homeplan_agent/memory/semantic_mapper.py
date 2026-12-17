"""SemanticObjectMapper — 用户提及物品 → 场景实体的语义映射接口。

解决中文物品提及 (如"马克杯") 到场景英文实体 (AI2-THOR objectType "Mug" /
稳定 object_id) 的映射。物品应取自场景 (场景目录), 而非硬编码物品列表。

接口约定 (留接口, 可替换实现):
    SemanticObjectMapper.map_mentions(command, object_catalog, task_type, user_id)
        → list[MappedObject]

内置实现:
- RuleObjectMapper: 场景目录子串匹配 + 最小中文类别词兜底 (无 LLM / 测试)
- LLMObjectMapper: 用小参数 LLM 结合场景目录判断中英文映射 (生产默认)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class MappedObject(BaseModel):
    """一次物品提及的映射结果。"""
    object_id: str = ""      # 场景实体稳定 ID (可定位时)
    category: str = ""       # 场景英文类别 (如 Mug / Cup)
    name: str = ""           # 场景实体名
    mention: str = ""        # 用户原始中文提及 (如 "马克杯")
    confidence: float = 0.0


class SemanticObjectMapper(ABC):
    """物品语义映射接口 (留接口: 可注入自定义小模型/服务实现)。"""

    @abstractmethod
    def map_mentions(
        self,
        command: str,
        object_catalog: list[dict[str, Any]],
        task_type: str = "",
        user_id: str = "",
    ) -> list[MappedObject]:
        """识别指令提到的物品并映射到场景实体。

        object_catalog: 场景物品目录, 每项 {"object_id","name","category","aliases","node_type",...}
        """
        ...


# ---------------------------------------------------------------------------
# 规则兜底 (无 LLM / 测试)
# ---------------------------------------------------------------------------

class RuleObjectMapper(SemanticObjectMapper):
    """规则兜底: 优先场景目录子串匹配, 未命中时用最小中文类别词映射。

    物品优先取自场景 (name/aliases 出现在指令中即命中);
    仅当场景目录无法命中时才回退到类别词映射 (保证无场景时可用)。
    """

    # 最小中文类别词 → 英文类别 (仅兜底, 不再是"物品列表")
    _CN_CATEGORY_MAP: dict[str, str] = {
        "马克杯": "Mug", "咖啡杯": "Mug", "杯子": "Cup", "杯": "Cup",
        "碗": "Bowl", "盘": "Plate", "碟": "Plate", "瓶": "Bottle",
        "锅": "Pot", "壶": "Kettle", "刀": "Knife", "叉": "Fork", "勺": "Spoon",
    }

    def map_mentions(self, command, object_catalog, task_type="", user_id=""):
        results: list[MappedObject] = []
        # 1. 场景目录匹配 (物品取自场景): name / aliases 子串命中
        for item in object_catalog or []:
            names = [item.get("name", "")] + list(item.get("aliases") or [])
            for nm in names:
                if nm and nm in command:
                    results.append(MappedObject(
                        object_id=item.get("object_id", ""),
                        category=item.get("category", ""),
                        name=item.get("name", ""),
                        mention=nm,
                        confidence=0.7,
                    ))
                    break
        # 2. 中文类别词兜底 (场景目录无命中时), 保留完整提及 (如"蓝杯")
        if not results:
            for cn, en in self._CN_CATEGORY_MAP.items():
                if cn in command:
                    results.append(MappedObject(
                        category=en, mention=_extract_mention(command, cn), confidence=0.5,
                    ))
                    break
        return results


def _extract_mention(command: str, word: str) -> str:
    """提取类别词前的修饰语 (颜色等) 组成完整提及: "蓝杯" → "蓝杯"。"""
    import re
    idx = command.find(word)
    if idx < 0:
        return word
    start = idx
    while start > 0 and re.match(r"[蓝红绿黄白黑粉紫灰大小新旧]", command[start - 1]):
        start -= 1
    return command[start:idx + len(word)]


# ---------------------------------------------------------------------------
# 小参数 LLM 实现 (生产默认)
# ---------------------------------------------------------------------------

class LLMObjectMapper(SemanticObjectMapper):
    """用小参数 LLM 结合场景目录判断中英文映射。

    llm_client: 已配置为小参数模型 (如 qwen-turbo) 的客户端。
    无需场景目录时也可仅按语义类别映射 (如 马克杯→Mug)。
    """

    def __init__(self, llm_client: Any):
        self._llm = llm_client

    def map_mentions(self, command, object_catalog, task_type="", user_id=""):
        if self._llm is None:
            return RuleObjectMapper().map_mentions(command, object_catalog, task_type, user_id)

        catalog = object_catalog or []
        # 精简目录以控制 prompt 长度
        slim = [
            {"object_id": c.get("object_id", ""), "name": c.get("name", ""),
             "category": c.get("category", ""), "aliases": c.get("aliases", [])}
            for c in catalog
        ]
        system = (
            "你是家居物品语义映射器。识别用户指令中提到的物品, 映射到场景中的实体。\n"
            "场景实体用英文类别(如 Mug/Cup/Bowl)和 object_id 表示。\n"
            "规则:\n"
            "1. 优先在场景目录中查找与指令物品匹配的实体 (名称/别名/类别语义)。\n"
            "2. 若指令物品(如'马克杯')在场景目录无精确实体, 输出其语义英文类别(如 Mug)。\n"
            "3. 输出 JSON 数组: [{\"object_id\":\"\",\"category\":\"Mug\",\"name\":\"\",\"mention\":\"马克杯\",\"confidence\":0.9}]\n"
            "4. 无物品提及时输出 []。"
        )
        user_prompt = (
            f"[agent=semantic_mapper]\n指令: {command}\n任务类型: {task_type}\n"
            f"场景目录: {slim if slim else '（无场景目录, 按语义类别映射）'}"
        )
        try:
            result = self._llm.chat_with_json(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user_prompt}],
                temperature=0.0,
            )
            mapped = [MappedObject.model_validate(m) for m in result] if isinstance(result, list) else []
            return mapped
        except Exception as e:
            # 不降级到硬编码规则, 直接打印错误
            print(f"[LLMObjectMapper] LLM mapping failed: {e}")
            return []


__all__ = ["MappedObject", "SemanticObjectMapper", "RuleObjectMapper", "LLMObjectMapper"]
