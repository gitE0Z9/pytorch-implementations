import torch
from torchvision.ops.boxes import box_convert, box_iou, nms

from ..configs.schema import InferenceCfg, PostProcessParameter


def greedy_nms(
    boxes: torch.Tensor,
    score: torch.Tensor,
    nms_thres: float,
    conf_thres: float,
) -> torch.Tensor:
    score, sort_index = score.sort(descending=True)
    boxes = box_convert(boxes[sort_index], "xywh", "xyxy")

    best_index = []
    removed_index = []
    for i, (b, c) in enumerate(zip(boxes, score)):
        if i in removed_index:
            continue
        if conf_thres >= c:
            continue
        best_index.append(sort_index[i].item())
        removed_index.append(i)
        iou = box_iou(b.unsqueeze(0), boxes[(i + 1) :])[0]

        removed_index.extend(iou.gt(nms_thres).nonzero().flatten().add(i + 1).tolist())

    return torch.tensor(best_index, dtype=torch.long, device=boxes.device)


def soft_nms(
    boxes: torch.Tensor,
    score: torch.Tensor,
    conf_threshold: float,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    boxes = box_convert(boxes, "xywh", "xyxy")
    score = score.clone()
    remaining = (score >= conf_threshold).nonzero().flatten()

    best_index = []
    while remaining.numel() > 0:
        index = remaining[score[remaining].argmax()]
        best_index.append(index.item())
        remaining = remaining[remaining != index]

        iou = box_iou(boxes[index].unsqueeze(0), boxes[remaining])[0]
        score[remaining] *= torch.exp(-(iou**2) / sigma)
        remaining = remaining[score[remaining] >= conf_threshold]

    best_index = torch.tensor(best_index, dtype=torch.long, device=boxes.device)
    return best_index, score[best_index]


def diou_nms(
    boxes: torch.Tensor,
    score: torch.Tensor,
    nms_threshold: float,
    conf_threshold: float,
    beta: float,
) -> torch.Tensor:
    score, sort_index = score.sort(descending=True)
    boxes = box_convert(boxes[sort_index], "xywh", "xyxy")

    best_index = []
    removed_index = []
    for i, b in enumerate(boxes):
        if i in removed_index:
            continue
        if conf_threshold >= score[i]:
            continue
        best_index.append(sort_index[i].item())

        other_b = boxes[(i + 1) :]
        iou = box_iou(b.unsqueeze(0), other_b)[0]
        enclosed_box = torch.stack(
            [
                torch.minimum(b[0], other_b[:, 0]),
                torch.minimum(b[1], other_b[:, 1]),
                torch.maximum(b[2], other_b[:, 2]),
                torch.maximum(b[3], other_b[:, 3]),
            ],
            1,
        )
        # squared distance of centers
        d = ((b[:2] + b[2:] - other_b[:, :2] - other_b[:, 2:]) / 2).pow(2).sum(1)
        c = (enclosed_box[:, 0:2] - enclosed_box[:, 2:4]).pow(2).sum(1)
        diou = iou - (d / c).pow(beta)

        removed_index.extend(
            diou.gt(nms_threshold).nonzero().flatten().add(i + 1).tolist()
        )

    return torch.tensor(best_index, dtype=torch.long, device=boxes.device)


def box_proximity(boxes: torch.Tensor, other_boxes: torch.Tensor) -> torch.Tensor:
    """manhattan distance of box corners, normalized by the enclosing box of each pair, equation 2 and 6 of [2012.00257]

    Args:
        boxes (torch.Tensor): boxes in format of (x1, y1, x2, y2), shape is (..., 4)
        other_boxes (torch.Tensor): boxes in format of (x1, y1, x2, y2), broadcastable with boxes

    Returns:
        torch.Tensor: proximity, 0 for identical boxes, 2 or higher for separated boxes, shape is (...)
    """
    size = torch.maximum(boxes[..., 2:], other_boxes[..., 2:]) - torch.minimum(
        boxes[..., :2], other_boxes[..., :2]
    )

    return ((boxes - other_boxes).abs() / torch.cat([size, size], -1)).sum(-1)


def suppress_confluent(
    proximity: torch.Tensor,
    score: torch.Tensor,
    confluence_threshold: float,
    conf_threshold: float,
    sigma: float,
    gaussian: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """suppress boxes close to the selected one

    Args:
        proximity (torch.Tensor): proximity to the selected box, shape is (N,)
        score (torch.Tensor): scores, shape is (N,)
        confluence_threshold (float): boxes with proximity up to it are suppressed
        conf_threshold (float): decayed scores have to be higher than it
        sigma (float): lower decays more, only used by gaussian
        gaussian (bool): decay scores instead of removing boxes

    Returns:
        tuple[torch.Tensor, torch.Tensor]: scores, mask of the remaining boxes, shape is (N,)
    """
    confluent = proximity <= confluence_threshold
    # official repo: decays linearly by proximity if not gaussian, here removes boxes as the paper
    # https://github.com/ashep29/confluence/blob/748c71e848b8a397df6ab0d6173ba890d8b585e2/confluence.py#L79-L85
    if not gaussian:
        return score, ~confluent

    # the paper gives no formula, follow the official repo
    # https://github.com/ashep29/confluence/blob/748c71e848b8a397df6ab0d6173ba890d8b585e2/confluence.py#L80-L81
    decay = torch.exp(-((1 - proximity) ** 2) / sigma)
    score = torch.where(confluent, score * decay, score)

    return score, score > conf_threshold


def confluence_nms(
    boxes: torch.Tensor,
    score: torch.Tensor,
    confluence_threshold: float,
    conf_threshold: float,
    sigma: float,
    gaussian: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # TODO: Claude is sloppy
    # C-NMS of Confluence [2012.00257], algorithm 2, keeps the highest score
    boxes = box_convert(boxes, "xywh", "xyxy")
    score = score.clone()
    remaining = (score > conf_threshold).nonzero().flatten()

    best_index = []
    while remaining.numel() > 0:
        index = remaining[score[remaining].argmax()]
        best_index.append(index.item())
        remaining = remaining[remaining != index]

        score[remaining], keep = suppress_confluent(
            box_proximity(boxes[index], boxes[remaining]),
            score[remaining],
            confluence_threshold,
            conf_threshold,
            sigma,
            gaussian,
        )
        remaining = remaining[keep]

    best_index = torch.tensor(best_index, dtype=torch.long, device=boxes.device)
    if gaussian:
        return best_index, score[best_index]

    return best_index


def confluence(
    boxes: torch.Tensor,
    score: torch.Tensor,
    confluence_threshold: float,
    conf_threshold: float,
    sigma: float,
    gaussian: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # Confluence [2012.00257], algorithm 1, keeps the box closest to its neighbors, weighted by score
    boxes = box_convert(boxes, "xywh", "xyxy")
    score = score.clone()
    remaining = (score > conf_threshold).nonzero().flatten()

    # mean proximity to neighbors, 0 without neighbors
    # official repo: recomputed after each selection, and other boxes count as 1 in the mean
    # https://github.com/ashep29/confluence/blob/748c71e848b8a397df6ab0d6173ba890d8b585e2/confluence.py#L125-L135
    proximity = box_proximity(boxes[remaining, None], boxes[None, remaining])
    neighbor = (proximity <= confluence_threshold).fill_diagonal_(False)
    mean_proximity = torch.zeros_like(score)
    mean_proximity[remaining] = proximity.where(neighbor, 0).sum(1) / neighbor.sum(
        1
    ).clamp(min=1)

    best_index = []
    while remaining.numel() > 0:
        weighted_proximity = mean_proximity[remaining] * (1 - score[remaining])
        # highest score on ties, e.g. identical boxes or boxes without neighbors
        candidates = remaining[weighted_proximity == weighted_proximity.min()]
        index = candidates[score[candidates].argmax()]
        # official repo: replaces the score with the highest one of its neighbors, not in the paper
        # https://github.com/ashep29/confluence/blob/748c71e848b8a397df6ab0d6173ba890d8b585e2/confluence.py#L149
        best_index.append(index.item())
        remaining = remaining[remaining != index]

        score[remaining], keep = suppress_confluent(
            box_proximity(boxes[index], boxes[remaining]),
            score[remaining],
            confluence_threshold,
            conf_threshold,
            sigma,
            gaussian,
        )
        remaining = remaining[keep]

    best_index = torch.tensor(best_index, dtype=torch.long, device=boxes.device)
    if gaussian:
        return best_index, score[best_index]

    return best_index


def fast_nms(
    boxes: torch.Tensor,
    score: torch.Tensor,
    nms_threshold: float,
    conf_threshold: float,
) -> torch.Tensor:
    score, sort_index = score.sort(descending=True)
    boxes = box_convert(boxes, "xywh", "xyxy")[sort_index]

    iou = box_iou(boxes, boxes).triu_(diagonal=1)
    max_iou, _ = iou.max(dim=0)
    best_index = torch.logical_and(max_iou < nms_threshold, score >= conf_threshold)
    best_index = sort_index[best_index]

    return best_index


def select_best_index(
    loc_detections: torch.Tensor,
    cls_detections: torch.Tensor,
    inference_config: InferenceCfg,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """nms of one class by inference_config.method

    Args:
        loc_detections (torch.Tensor): boxes in format of (x, y, w, h), shape is (N, 4)
        cls_detections (torch.Tensor): scores, shape is (N,)
        inference_config (InferenceCfg): post process config for nms

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]: indices of the kept boxes, shape is (?,), soft-nms and gaussian confluence also return their decayed scores
    """
    method = inference_config.method
    nms_threshold = inference_config.nms_threshold
    conf_threshold = inference_config.conf_threshold
    parameters = inference_config.postprocess_parameter or PostProcessParameter()

    if method == "greedy":
        best_index = greedy_nms(
            loc_detections,
            cls_detections,
            nms_threshold,
            conf_threshold,
        )
    elif method == "soft":
        return soft_nms(
            loc_detections,
            cls_detections,
            conf_threshold,
            sigma=parameters.sigma,
        )
    elif method == "diou":
        best_index = diou_nms(
            loc_detections,
            cls_detections,
            nms_threshold,
            conf_threshold,
            beta=parameters.beta,
        )
    elif method == "confluence_nms":
        return confluence_nms(
            loc_detections,
            cls_detections,
            parameters.confluence_threshold,
            conf_threshold,
            sigma=parameters.sigma,
            gaussian=parameters.gaussian,
        )
    elif method == "confluence":
        return confluence(
            loc_detections,
            cls_detections,
            parameters.confluence_threshold,
            conf_threshold,
            sigma=parameters.sigma,
            gaussian=parameters.gaussian,
        )
    elif method == "fast":
        best_index = fast_nms(
            loc_detections,
            cls_detections,
            nms_threshold,
            conf_threshold,
        )
    elif method == "torchvision":
        boxes = box_convert(loc_detections, "xywh", "xyxy")
        best_index = nms(boxes, cls_detections, nms_threshold)
        best_index = best_index[cls_detections[best_index] >= conf_threshold]
    # only confidence threshold
    elif method == "":
        best_index = cls_detections.ge(conf_threshold).nonzero().view(-1)
    else:
        raise NotImplementedError

    return best_index
