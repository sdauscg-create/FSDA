import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversal(torch.autograd.Function):

    @staticmethod
    def forward(ctx, tensor, coefficient):
        ctx.coefficient = float(coefficient)
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


def grl_coefficient(iteration, max_iterations, gamma=10.0):
    progress = min(max(float(iteration) / max(float(max_iterations), 1.0), 0.0), 1.0)
    return 2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0


def normalized_self_information(logits, epsilon=1e-6):
    probability = torch.softmax(logits, dim=1).clamp_min(epsilon)
    classes = max(logits.shape[1], 2)
    return -probability * torch.log(probability) / math.log(classes)


def linear_mk_mmd(source, target, kernel_multipliers):
    """Linear-time unbiased MK-MMD over a mini-batch."""
    count = min(source.shape[0], target.shape[0])
    if count < 2:
        return source.sum() * 0.0
    if count % 2:
        count -= 1
    source = source[:count]
    target = target[:count]
    combined = torch.cat([source.detach(), target.detach()], dim=0)
    distances = torch.cdist(combined, combined).pow(2)
    positive = distances[distances > 0]
    bandwidth = positive.median() if positive.numel() else distances.new_tensor(1.0)
    bandwidth = bandwidth.clamp_min(1e-6)

    loss = source.new_tensor(0.0)
    for index in range(0, count, 2):
        s1, s2 = source[index], source[index + 1]
        t1, t2 = target[index], target[index + 1]
        for multiplier in kernel_multipliers:
            scale = bandwidth * float(multiplier)
            kernel = lambda a, b: torch.exp(-((a - b).pow(2).sum()) / scale)
            loss = loss + kernel(s1, s2) + kernel(t1, t2)
            loss = loss - kernel(s1, t2) - kernel(s2, t1)
    return loss / (count / 2.0 * len(kernel_multipliers))


def cosine_discrepancy_map(probability_a, probability_b):
    numerator = (probability_a * probability_b).sum(dim=1, keepdim=True)
    denominator = (
        probability_a.norm(dim=1, keepdim=True) *
        probability_b.norm(dim=1, keepdim=True)
    ).clamp_min(1e-6)
    return (1.0 - numerator / denominator).clamp(0.0, 1.0)


def parameter_cosine_loss(module_a, module_b):
    vector_a = torch.cat([parameter.reshape(-1) for parameter in module_a.parameters()])
    vector_b = torch.cat([parameter.reshape(-1) for parameter in module_b.parameters()])
    return F.cosine_similarity(vector_a, vector_b, dim=0) + 1.0


class OutputDiscriminator(nn.Module):

    def __init__(self, in_channels, channels=(64, 128, 256, 512)):
        super().__init__()
        layers = []
        current = in_channels
        for channel in channels:
            layers.extend([
                nn.Conv2d(current, channel, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            current = channel
        layers.append(nn.Conv2d(current, 1, 4, stride=2, padding=1))
        self.network = nn.Sequential(*layers)

    def forward(self, tensor):
        return self.network(tensor)


class AuxiliarySegHead(nn.Module):

    def __init__(self, in_channels=320, channels=256, num_classes=12):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(channels, num_classes, 1),
        )

    def forward(self, feature):
        return self.block(feature)


def prototype_contrastive_loss(features, labels, prototypes, temperature):
    valid = labels.ne(255)
    if not valid.any():
        return features.sum() * 0.0
    feature = F.normalize(features[valid], dim=1)
    prototype = F.normalize(prototypes, dim=1)
    logits = feature @ prototype.t() / float(temperature)
    return F.cross_entropy(logits, labels[valid])


def reverse_cross_entropy(logits, labels, ignore_index=255, epsilon=1e-4):
    """Reverse CE used by ProDA, with ignored pixels removed from the mean."""
    valid = labels.ne(ignore_index)
    if not valid.any():
        return logits.sum() * 0.0
    safe_labels = labels.clone()
    safe_labels[~valid] = 0
    one_hot = F.one_hot(safe_labels, logits.shape[1]).permute(0, 3, 1, 2)
    one_hot = one_hot.to(dtype=logits.dtype).clamp(min=epsilon, max=1.0)
    probability = torch.softmax(logits, dim=1).clamp_min(epsilon)
    loss = -(probability * one_hot.log()).sum(dim=1)
    return loss[valid].mean()


def classwise_top_fraction_mask(confidence, labels, fraction, minimum=0.0,
                                ignore_index=255):
    """Keep the most confident fraction for every predicted class."""
    keep = torch.zeros_like(confidence, dtype=torch.bool)
    fraction = min(max(float(fraction), 0.0), 1.0)
    for class_index in labels.unique():
        class_index = int(class_index.item())
        if class_index == ignore_index:
            continue
        class_mask = labels.eq(class_index) & confidence.ge(float(minimum))
        values = confidence[class_mask]
        if not values.numel() or fraction <= 0.0:
            continue
        count = max(1, int(math.ceil(values.numel() * fraction)))
        threshold = values.topk(count, sorted=False).values.min()
        keep |= class_mask & confidence.ge(threshold)
    return keep
