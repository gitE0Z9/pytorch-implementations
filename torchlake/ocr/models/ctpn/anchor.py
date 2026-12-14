import torch


class PriorBox:
    def __init__(
        self,
        min_size: int = 11,
        max_size: int = 273,
        num_anchors: int = 10,
    ):
        """prior box of CTPN

        from min size to max size is a geometric series. ratio in the paper is 0.7
        anchor width is fixed at 16

        Args:
            min_size (int, optional): min height of anchor. Defaults to 11.
            max_size (int, optional): max height of anchor. Defaults to 273.
            num_anchors (int, optional): number of anchors. Defaults to 10.
        """
        self.min_size = min_size
        self.max_size = max_size
        self.num_anchors = num_anchors

    def build_anchors(self) -> torch.Tensor:
        """build anchors

        Returns:
            torch.Tensor: anchors, in format of (cx, cy, w, h), in shape of (#num_anchor * #num_grid_y * #num_grid_x, 4)
        """
        anchors = []
        ratio = (self.min_size / self.max_size) ** (1 / (self.num_anchors - 1))

        w = 16
        for i in range(self.num_anchors):
            h = round(self.max_size * ratio**i)
            anchors.append([w, h])

        anchors = torch.Tensor(anchors)
        anchors.clamp_(self.min_size, self.max_size)
        return anchors
