from .graph_baseline import GraphBaseline
from .graph_red import GraphRED
from .graph_nc import GraphNC
from .graph_gs import GraphGS
from .graph_aw import GraphAW


class GraphBaseBuilder:
    """
    Factory class for building graph variants.

    Usage:
        builder = GraphBaseBuilder(config)
        data, storage_stats = builder.build(data)
    """

    def __init__(self, config):
        self.config = config or {}

        self.graph_type = self.config.get("graph_type", "baseline")

        self.graph_class = self._select_graph_class()

    # -------------------------------------------------
    # Graph Selection
    # -------------------------------------------------

    def _select_graph_class(self):

        if self.graph_type == "baseline":
            return GraphBaseline

        elif self.graph_type == "red":
            return GraphRED

        elif self.graph_type == "nc":
            return GraphNC

        elif self.graph_type == "gs":
            return GraphGS

        elif self.graph_type == "aw":
            return GraphAW

        else:
            raise ValueError(f"Unsupported graph_type: {self.graph_type}")

    # -------------------------------------------------
    # Build Interface
    # -------------------------------------------------

    def build(self, data):
        graph_instance = self.graph_class(self.config)
        return graph_instance.build(data)
