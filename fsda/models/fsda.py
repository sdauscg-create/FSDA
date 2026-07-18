from copy import deepcopy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from mmseg.models import build_segmentor
from mmseg.models.builder import SEGMENTORS
from mmseg.models.segmentors.base import BaseSegmentor

from .wte import WaveletTransformEnhancement


@SEGMENTORS.register_module()
class FSDA(BaseSegmentor):

    def __init__(
        self,
        student,
        wte,
        ema_momentum=0.99,
        pseudo_threshold=0.95,
        target_loss_weight=1.0,
        ignore_index=255,
        train_cfg=None,
        test_cfg=None,
        init_cfg=None,
    ):
        super().__init__(init_cfg)
        self.student = build_segmentor(student)
        self.teacher = deepcopy(self.student)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.wte = WaveletTransformEnhancement(**wte)
        self.ema_momentum = float(ema_momentum)
        self.pseudo_threshold = float(pseudo_threshold)
        self.target_loss_weight = float(target_loss_weight)
        self.ignore_index = int(ignore_index)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.num_classes = self.student.num_classes
        self.align_corners = self.student.align_corners
        self.register_buffer(
            'local_iter', torch.zeros((), dtype=torch.long))

    def init_weights(self):
        self.student.init_weights()
        self._copy_student_to_teacher()

    @torch.no_grad()
    def _copy_student_to_teacher(self):
        self.teacher.load_state_dict(self.student.state_dict(), strict=True)
        self.teacher.requires_grad_(False)
        self.teacher.eval()

    @torch.no_grad()
    def _update_teacher(self):
        momentum = self.ema_momentum
        student_parameters = dict(self.student.named_parameters())
        for name, teacher_parameter in self.teacher.named_parameters():
            teacher_parameter.mul_(momentum).add_(
                student_parameters[name], alpha=1.0 - momentum)

        student_buffers = dict(self.student.named_buffers())
        for name, teacher_buffer in self.teacher.named_buffers():
            student_buffer = student_buffers[name]
            if teacher_buffer.dtype.is_floating_point:
                teacher_buffer.mul_(momentum).add_(
                    student_buffer, alpha=1.0 - momentum)
            else:
                teacher_buffer.copy_(student_buffer)

    def train(self, mode=True):
        super().train(mode)
        self.student.train(mode)
        self.teacher.eval()
        return self

    def extract_feat(self, img):
        return self.student.extract_feat(img)

    def encode_decode(self, img, img_metas):
        return self.student.encode_decode(img, img_metas)

    @staticmethod
    def _per_image_cross_entropy(logits, labels, valid_mask=None):
        pixel_loss = F.cross_entropy(
            logits,
            labels,
            reduction='none',
            ignore_index=255,
        )
        valid = labels.ne(255)
        if valid_mask is not None:
            valid = valid & valid_mask.bool()
        valid = valid.to(pixel_loss.dtype)
        denominator = valid.flatten(1).sum(1).clamp_min(1.0)
        return (pixel_loss * valid).flatten(1).sum(1) / denominator

    @staticmethod
    def _pixel_accuracy(logits, labels):
        valid = labels.ne(255)
        correct = logits.argmax(dim=1).eq(labels) & valid
        denominator = valid.sum().clamp_min(1)
        return correct.sum().float() / denominator.float()

    def forward_train(
        self,
        img,
        img_metas,
        gt_semantic_seg,
        source_valid_mask,
        target_img,
        target_img_metas,
        target_valid_mask,
    ):
        labels = gt_semantic_seg.squeeze(1).long()
        source_valid = source_valid_mask.squeeze(1).bool()
        target_valid = target_valid_mask.squeeze(1).bool()

        enhanced, alpha = self.wte(
            img,
            target_img,
            self.local_iter,
            source_valid_mask,
        )
        source_logits = self.student.encode_decode(img, img_metas)
        enhanced_logits = self.student.encode_decode(enhanced, img_metas)

        source_original_ce = self._per_image_cross_entropy(
            source_logits, labels, source_valid).mean()
        source_enhanced_ce = self._per_image_cross_entropy(
            enhanced_logits, labels, source_valid).mean()
        source_loss = 0.5 * (
            source_original_ce + source_enhanced_ce)

        self.teacher.eval()
        with torch.no_grad():
            teacher_logits = self.teacher.encode_decode(
                target_img, target_img_metas)
            probabilities = torch.softmax(teacher_logits, dim=1)
            confidence, pseudo_labels = probabilities.max(dim=1)
            valid_count = target_valid.flatten(1).sum(1).clamp_min(1)
            confident_count = (
                confidence.gt(self.pseudo_threshold) & target_valid
            ).flatten(1).sum(1)
            image_confidence = (
                confident_count.float() / valid_count.float())

        target_logits = self.student.encode_decode(
            target_img, target_img_metas)
        target_ce = self._per_image_cross_entropy(
            target_logits, pseudo_labels, target_valid)
        target_loss = (image_confidence * target_ce).mean()
        total_loss = source_loss + self.target_loss_weight * target_loss

        return {
            'loss_total': total_loss,
            'source_original_ce': source_original_ce.detach(),
            'source_enhanced_ce': source_enhanced_ce.detach(),
            'target_weighted_ce': target_loss.detach(),
            'source_accuracy': self._pixel_accuracy(
                source_logits, labels).detach(),
            'mean_target_confidence': image_confidence.mean().detach(),
            'alpha': total_loss.new_tensor(alpha),
        }

    def train_step(self, data_batch, optimizer, **kwargs):
        optimizer.zero_grad()
        img = data_batch['img']
        img_metas = data_batch['img_metas']
        labels = data_batch['gt_semantic_seg'].squeeze(1).long()
        source_valid_mask = data_batch['source_valid_mask']
        source_valid = source_valid_mask.squeeze(1).bool()
        target_img = data_batch['target_img']
        target_img_metas = data_batch['target_img_metas']
        target_valid = data_batch['target_valid_mask'].squeeze(1).bool()

        enhanced, alpha = self.wte(
            img,
            target_img,
            self.local_iter,
            source_valid_mask,
        )

        source_logits = self.student.encode_decode(img, img_metas)
        source_original_ce = self._per_image_cross_entropy(
            source_logits, labels, source_valid).mean()
        source_accuracy = self._pixel_accuracy(source_logits, labels)
        (0.5 * source_original_ce).backward()
        del source_logits

        enhanced_logits = self.student.encode_decode(enhanced, img_metas)
        source_enhanced_ce = self._per_image_cross_entropy(
            enhanced_logits, labels, source_valid).mean()
        (0.5 * source_enhanced_ce).backward()
        del enhanced_logits

        self.teacher.eval()
        with torch.no_grad():
            teacher_logits = self.teacher.encode_decode(
                target_img, target_img_metas)
            probabilities = torch.softmax(teacher_logits, dim=1)
            confidence, pseudo_labels = probabilities.max(dim=1)
            valid_count = target_valid.flatten(1).sum(1).clamp_min(1)
            confident_count = (
                confidence.gt(self.pseudo_threshold) & target_valid
            ).flatten(1).sum(1)
            image_confidence = (
                confident_count.float() / valid_count.float())

        target_logits = self.student.encode_decode(
            target_img, target_img_metas)
        target_ce = self._per_image_cross_entropy(
            target_logits, pseudo_labels, target_valid)
        target_loss = (image_confidence * target_ce).mean()
        (self.target_loss_weight * target_loss).backward()
        del target_logits

        optimizer.step()
        self._update_teacher()
        self.local_iter.add_(1)

        source_loss = 0.5 * (
            source_original_ce.detach() + source_enhanced_ce.detach())
        total_loss = (
            source_loss +
            self.target_loss_weight * target_loss.detach()
        )
        _, log_vars = self._parse_losses({
            'loss_total': total_loss,
            'source_original_ce': source_original_ce.detach(),
            'source_enhanced_ce': source_enhanced_ce.detach(),
            'target_weighted_ce': target_loss.detach(),
            'source_accuracy': source_accuracy.detach(),
            'mean_target_confidence': image_confidence.mean().detach(),
            'alpha': total_loss.new_tensor(alpha),
        })

        if dist.is_available() and dist.is_initialized():
            iteration = self.local_iter.clone()
            dist.broadcast(iteration, src=0)
            self.local_iter.copy_(iteration)

        return {
            'log_vars': log_vars,
            'num_samples': len(data_batch['img_metas']),
        }

    def simple_test(self, img, img_meta, **kwargs):
        return self.student.simple_test(img, img_meta, **kwargs)

    def aug_test(self, imgs, img_metas, **kwargs):
        return self.student.aug_test(imgs, img_metas, **kwargs)
