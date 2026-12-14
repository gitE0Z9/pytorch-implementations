import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops import box_convert, box_iou

from torchlake.object_detection.constants.schema import DetectorContext
from torchlake.object_detection.utils.train import build_flatten_targets


class CTPNLoss(nn.Module):
    def __init__(
        self,
        anchors: torch.Tensor,
        context: DetectorContext,
        positive_threshold: float = 0.7,
        negative_threshold: float = 0.5,
        lambda_coord: float = 1,
        lambda_offset: float = 2,
    ):
        super().__init__()
        self.anchors = anchors
        self.device = context.device
        self.lambda_coord = lambda_coord
        self.lambda_offset = lambda_offset
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold

    def encode(self, gt: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """encode gt loc information

        Args:
            gt (torch.Tensor): flatten target tensors, shape is (?, 5)
            anchors (torch.Tensor): anchors, shape is (8732, 4)

        Returns:
            torch.Tensor: target tensors
        """

        g_cxcy = (gt[:, :2] - anchors[:, :2]) / anchors[:, 2:]
        g_wh = gt[:, 2:].log() - anchors[:, 2:].log()

        return torch.cat([g_cxcy, g_wh], -1)

    def match(
        self,
        gt_batch: torch.Tensor,
        spans: torch.Tensor,
        anchors: torch.Tensor,
    ) -> torch.Tensor:
        """matching between any truths and any priors

        if anchor has overlap higher than threshold, then match
        if anchor has best overlap, then match

        Args:
            gt_batch (torch.Tensor): flatten target tensors, shape is (?, 5)
            spans (torch.Tensor): number of gt of each image, shape is (batch size,)
            anchors (torch.Tensor): anchors, shape is (8732, 4)

        Returns:
            torch.Tensor: matched targets, shape is (batch size, 8732, 5)
        """
        num_boxes = anchors.size(0)

        # ?, num_boxes
        ious = box_iou(
            box_convert(gt_batch[:, :4], "cxcywh", "xyxy"),
            box_convert(anchors, "cxcywh", "xyxy"),
        )

        target = []
        offset = 0
        for span in spans:
            # num_gt, num_boxes
            iou = ious[offset : offset + span]
            # num_gt, 5
            gt = gt_batch[offset : offset + span]

            # num_boxes, 2+1+1=3
            placeholder = torch.zeros(num_boxes, 4).to(self.device)

            # shape is (num_boxes,), assign gt to acceptable anchor
            best_gt_overlap, best_gt_idx = iou.max(0)
            over_threshold = best_gt_overlap > self.positive_threshold
            # shape is (?,)
            gt_idx_of_acceptable_prior = best_gt_idx[over_threshold]
            # ??,5
            placeholder[over_threshold] = torch.cat(
                [
                    self.encode(
                        gt[gt_idx_of_acceptable_prior, [1, 3]],
                        anchors[over_threshold, [1, 3]],
                    ),
                    # offset
                    torch.ones_like(gt_idx_of_acceptable_prior)[:, None],
                ],
                1,
            )

            # shape is (num_gt,), assign best anchor
            best_prior_idx = iou.argmax(1)

            # num_gt, 4
            placeholder[best_prior_idx] = torch.cat(
                [
                    self.encode(gt[:, [1, 3]], anchors[best_prior_idx]),
                    # offset
                    torch.ones_like(best_prior_idx)[:, None],
                ],
                1,
            )

            # ignored
            ignored_idx = iou.lt(self.negative_threshold)

            target.append(placeholder)

            offset += span

        # B, A*H*W, 4
        return torch.stack(target)

    def calc_loc_loss(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        positive_count: torch.Tensor,
    ) -> torch.Tensor:
        # ?, 4
        loc_loss = F.smooth_l1_loss(pred, gt, reduction="none")

        loc_loss = torch.sum(
            loc_loss / positive_count.repeat_interleave(positive_count)[:, None]
        )

        return loc_loss

    def calc_offset_loss(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
    ) -> torch.Tensor: ...

    def calc_cls_loss(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(pred, gt)

    def forward(
        self,
        pred: tuple[torch.Tensor, torch.Tensor],
        gt: list[list[list[int]]],
    ) -> torch.Tensor:
        """forward

        Args:
            pred (tuple[torch.Tensor, torch.Tensor]): location pred, confidence pred
            gt (list[list[list[int]]]): groundtruth list

        Returns:
            torch.Tensor: loss
        """
        # batch size, num boxes, 3 # batch size, num boxes, 1
        loc_pred, conf_pred = pred[:, :, :3], pred[:, :, 3:4]

        # shape is (B, 5), format is (cx, cy, w, h, p)
        gt, spans = build_flatten_targets(gt, delta_coord=False)
        gt = gt.to(self.device)
        # shape is (batch size, 8732, 5)
        # unmatched will gain 0 as background
        target = self.match(gt, spans, self.anchors)

        # batch size, 8732
        positive_mask = target[:, :, 4].gt(0).long()

        # batch size
        positive_count = positive_mask.sum(1)
        remained_batch_indices = positive_count > 0

        # ? (all positive indices)
        positive_indices = positive_mask.view(-1).nonzero().squeeze_(-1)

        loc_loss = self.calc_loc_loss(
            loc_pred[remained_batch_indices].view(-1, 4)[positive_indices],
            target[remained_batch_indices, :, :4].view(-1, 4)[positive_indices],
            positive_count,
        )

        offset_loss = self.calc_offset_loss(loc_pred, target)

        cls_loss = self.calc_cls_loss(conf_pred, target[:, :, 4])

        return (
            cls_loss + self.lambda_coord * loc_loss + self.lambda_offset * offset_loss
        )
