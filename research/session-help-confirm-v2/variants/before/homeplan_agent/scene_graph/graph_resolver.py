from __future__ import annotations


from homeplan_agent.runtime.object_resolver import mention_score
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode

# Chinese → AI2-THOR objectType mapping
CHINESE_TO_AI2THOR_TYPES: dict[str, list[str]] = {
    "杯子": ["Mug", "Cup"],
    "水杯": ["Mug", "Cup"],
    "玻璃杯": ["Mug", "Cup"],
    "咖啡杯": ["Mug", "Cup"],
    "水槽": ["Sink", "SinkBasin"],
    "洗碗池": ["Sink", "SinkBasin"],
    "水池": ["Sink", "SinkBasin"],
    "苹果": ["Apple"],
    "盘子": ["Plate"],
    "碗": ["Bowl"],
    "饭": ["Bowl"],
    "桌子": ["DiningTable", "CoffeeTable", "SideTable", "Desk"],
    "餐桌": ["DiningTable"],
    "茶几": ["CoffeeTable"],
    "边桌": ["SideTable"],
    "书桌": ["Desk"],
    "柜子": ["Cabinet"],
    "抽屉": ["Drawer"],
    "冰箱": ["Fridge"],
    "微波炉": ["Microwave"],
    "沙发": ["Sofa", "ArmChair"],
    "床": ["Bed"],
    "电视": ["Television"],
    "遥控器": ["RemoteControl"],
    "刀": ["Knife"],
    "叉子": ["Fork"],
    "勺子": ["Spoon"],
    "锅": ["Pot", "Pan"],
    "平底锅": ["Pan"],
    "瓶子": ["Bottle"],
    "面包": ["Bread"],
    "书": ["Book"],
    "枕头": ["Pillow"],
    "灯": ["FloorLamp", "DeskLamp"],
    "盆栽": ["HousePlant"],
    "毛巾": ["Towel"],
    "鸡蛋": ["Egg"],
    "蛋": ["Egg"],
    "桌台": ["CounterTop"],
    "灶台": ["CounterTop"],
    "台面": ["CounterTop"],
    "操作台": ["CounterTop"],
    "灶": ["StoveBurner"],
    "炉子": ["StoveBurner"],
    "番茄": ["Tomato"],
    "西红柿": ["Tomato"],
    "土豆": ["Potato"],
    "生菜": ["Lettuce"],
    "牛奶": ["Milk"],
    "黄油": ["Butter"],
    "盐": ["Salt"],
    "胡椒": ["Pepper"],
}


class GraphResolver:
    """Resolves natural-language queries to SceneNodes using the HomeSceneGraph."""

    def __init__(self, graph: HomeSceneGraph):
        self.graph = graph

    def resolve_node(
        self,
        query: str,
        node_types: list[str] | None = None,
        prefer_visible: bool = True,
        prefer_reachable: bool = True,
        prefer_pickupable: bool = True,
    ) -> SceneNode | None:
        candidates = [node for node in self.graph.nodes if not node_types or node.node_type in node_types]
        return self._pick_best(self.matching_nodes(query, candidates), prefer_visible, prefer_reachable, prefer_pickupable)

    @staticmethod
    def matching_nodes(query, candidates):
        """Return equally specific matches from the caller's eligible scene nodes."""
        scored = []
        for node in candidates:
            category = node.properties.get("category", "")
            labels = [node.name, *node.aliases, category]
            labels.extend(alias for alias, types in CHINESE_TO_AI2THOR_TYPES.items() if category in types)
            score = mention_score(query, node.node_id, labels)
            if score[0]:
                scored.append((score, node))
        best = max((score for score, _ in scored), default=None)
        return [node for score, node in scored if score == best]

    def find_receptacle(self, query: str) -> SceneNode | None:
        eligible = [n for n in self.graph.nodes if n.properties.get("receptacle")]
        return self._pick_best(self.matching_nodes(query, eligible), True, True, False)

    def find_pickupable_object(self, query: str) -> SceneNode | None:
        eligible = [n for n in self.graph.nodes if n.properties.get("pickupable", n.properties.get("graspable"))]
        return self._pick_best(self.matching_nodes(query, eligible), True, True, True)

    def has_edge(self, source: str, relation: str, target: str) -> bool:
        return self.graph.has_edge(source, relation, target)

    def find_edges_from(self, source: str, relation: str | None = None) -> list:
        return self.graph.get_edges(source=source, relation=relation)

    def find_edges_to(self, target: str, relation: str | None = None) -> list:
        return self.graph.get_edges(target=target, relation=relation)

    def is_visible(self, robot_id: str, object_id: str) -> bool:
        return self.graph.has_edge(robot_id, "visible", object_id)

    def is_reachable(self, robot_id: str, object_id: str) -> bool:
        return self.graph.has_edge(robot_id, "reachable", object_id)

    def is_graspable(self, robot_id: str, object_id: str) -> bool:
        return self.graph.has_edge(robot_id, "graspable", object_id)

    def _pick_best(
        self,
        nodes: list[SceneNode],
        prefer_visible: bool,
        prefer_reachable: bool,
        prefer_pickupable: bool,
    ) -> SceneNode | None:
        if not nodes:
            return None
        # Score each node
        scored = []
        robot = self.graph.get_robot_node()
        robot_id = robot.node_id if robot else ""
        for node in nodes:
            score = 0
            vis = node.properties.get("visible", False)
            pick = node.properties.get("pickupable", False)
            is_receptacle = node.properties.get("receptacle", False)
            dist = node.properties.get("distance", 999)

            if prefer_visible and vis:
                score += 100
            if is_receptacle:
                score += 60  # Prefer receptacle nodes for target operations
            if prefer_reachable and self.is_reachable(robot_id, node.node_id):
                score += 50
            if prefer_pickupable and pick:
                score += 30
            # Closer is better
            if isinstance(dist, (int, float)):
                score -= dist * 10
            scored.append((score, node))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1] if scored else None
