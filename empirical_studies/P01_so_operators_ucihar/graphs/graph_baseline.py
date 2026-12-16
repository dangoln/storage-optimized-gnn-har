import torch


class GraphBaseline:
    """
    Baseline graph (no structural optimisation).

    All graph variants (SP, NC, GS, AW, etc.)
    inherit from this class and override _apply_structure().
    """

    def __init__(self, config=None):
        self.config = config or {}

    # -------------------------------------------------
    # Public API
    # -------------------------------------------------

    def build(self, data):
        """
        Applies structural modification (if any)
        and computes storage statistics.
        """

        data = self._apply_structure(data)
        storage_stats = self._compute_storage(data)

        return data, storage_stats

    # -------------------------------------------------
    # Internal Methods (Overridable)
    # -------------------------------------------------

    def _apply_structure(self, data):
        """
        Baseline: do nothing.
        Child classes override this.
        """
        return data

    def _compute_storage(self, data):
        """
        Compute graph storage proxy (GSP).

        Here we use number of edges as proxy.
        """

        if not hasattr(data, "edge_index"):
            raise ValueError("Data object must contain edge_index.")

        gsp = data.edge_index.shape[1]

        return {
            "gsp": gsp
        }
