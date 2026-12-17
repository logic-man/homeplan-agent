"""Prevent impossible fixture parents from creating simulator containment cycles."""
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder


class Controller:
    visibility_distance = 1.5

    def get_metadata(self):
        return {
            "objects": [
                obj("counter", "CounterTop", ["machine", "toaster", "plate"], ["machine", "toaster", "plate"]),
                obj("machine", "CoffeeMachine", ["counter"], ["counter", "mug"]),
                obj("toaster", "Toaster", ["counter"], ["counter"]),
                obj("plate", "Plate", ["counter", "drawer"], ["counter", "drawer"], pickupable=True),
                obj("drawer", "Drawer", ["plate"], ["plate"]),
                obj("mug", "Mug", ["machine", "counter"], [], pickupable=True),
                obj("bowl", "Bowl", ["counter"], ["apple"], pickupable=True),
                obj("apple", "Apple", ["bowl"], [], pickupable=True),
            ],
        }


def obj(identity, kind, parents, children, pickupable=False):
    return {"objectId": identity, "objectType": kind, "name": identity,
            "parentReceptacles": parents, "receptacleObjectIds": children,
            "pickupable": pickupable, "receptacle": bool(children)}


def test_impossible_fixtures_are_not_nested_under_countertop_objects():
    graph = AI2ThorSceneGraphBuilder(Controller()).build("FloorPlan9")
    assert graph.get_node("counter").properties["parent_receptacles"] == []
    assert graph.get_node("drawer").properties["parent_receptacles"] == []
    assert graph.get_node("machine").properties["receptacle_object_ids"] == ["mug"]
    assert graph.get_node("plate").properties["receptacle_object_ids"] == []
    assert graph.get_node("mug").properties["parent_receptacles"] == ["machine", "counter"]
    assert graph.get_node("apple").properties["parent_receptacles"] == ["bowl"]
    attach_edges = {
        (edge.source, edge.relation, edge.target)
        for edge in graph.edges
    }
    assert ("machine", "on", "counter") in attach_edges
    assert ("machine", "contains", "counter") not in attach_edges
    assert ("counter", "inside", "machine") not in attach_edges
    assert ("bowl", "contains", "apple") in attach_edges
