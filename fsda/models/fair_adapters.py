from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.models import build_segmentor
from mmseg.models.builder import SEGMENTORS
from mmseg.models.segmentors.base import BaseSegmentor
from mmseg.ops import resize

from .fair_losses import (
    classwise_top_fraction_mask,
    AuxiliarySegHead,
    GradientReversal,
    OutputDiscriminator,
    cosine_discrepancy_map,
    grl_coefficient,
    linear_mk_mmd,
    normalized_self_information,
    parameter_cosine_loss,
    prototype_contrastive_loss,
    reverse_cross_entropy,
)


class FairUDAAdapter(BaseSegmentor):

    def __init__(self, student, algorithm=None, ignore_index=255,
                 train_cfg=None, test_cfg=None, init_cfg=None):
        super().__init__(init_cfg)
        self.student = build_segmentor(student)
        self.algorithm = algorithm or {}
        self.ignore_index = int(ignore_index)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.num_classes = self.student.num_classes
        self.align_corners = self.student.align_corners
        self.register_buffer('local_iter', torch.zeros((), dtype=torch.long))

    def init_weights(self):
        self.student.init_weights()

    def extract_feat(self, img):
        return self.student.extract_feat(img)

    def encode_decode(self, img, img_metas):
        return self.student.encode_decode(img, img_metas)

    def forward_train(self, img, img_metas, **kwargs):
        raise RuntimeError('Fair adapters perform optimization in train_step.')

    def simple_test(self, img, img_meta, **kwargs):
        logits = self.encode_decode(img, img_meta)
        return list(logits.argmax(dim=1).cpu().numpy())

    def aug_test(self, imgs, img_metas, **kwargs):
        logits = [self.encode_decode(img, meta) for img, meta in zip(imgs, img_metas)]
        return list(torch.stack(logits).mean(0).argmax(dim=1).cpu().numpy())

    def discriminator_modules(self):
        return []

    def optimizer_parameters(self, name):
        discriminator_ids = {
            id(parameter)
            for module in self.discriminator_modules()
            for parameter in module.parameters()
        }
        if name == 'discriminator':
            return [
                parameter
                for module in self.discriminator_modules()
                for parameter in module.parameters()
                if parameter.requires_grad
            ]
        if name != 'segmentor':
            raise KeyError(name)
        return [
            parameter for parameter in self.parameters()
            if parameter.requires_grad and id(parameter) not in discriminator_ids
        ]

    def _features_logits(self, image, head=None):
        features = self.student.extract_feat(image)
        decoder = self.student.decode_head if head is None else head
        prelogit = decoder.forward_features(features)
        logits = decoder.cls_seg(prelogit)
        logits = resize(
            logits,
            size=image.shape[2:],
            mode='bilinear',
            align_corners=False,
        )
        return features, prelogit, logits

    @staticmethod
    def _labels(batch):
        return batch['gt_semantic_seg'].squeeze(1).long()

    @staticmethod
    def _valid(batch, key):
        return batch[key].squeeze(1).bool()

    def _segmentation_loss(self, logits, labels, valid_mask):
        loss = F.cross_entropy(
            logits, labels, ignore_index=self.ignore_index, reduction='none')
        valid = labels.ne(self.ignore_index) & valid_mask
        return (loss * valid.float()).sum() / valid.sum().clamp_min(1)

    @staticmethod
    def _domain_loss(logits, source):
        value = 0.0 if source else 1.0
        target = torch.full_like(logits, value)
        return F.binary_cross_entropy_with_logits(logits, target)

    @staticmethod
    def _set_requires_grad(modules, enabled):
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(enabled)

    def _finish(self, losses, batch):
        _, log_vars = self._parse_losses({
            key: value.detach() for key, value in losses.items()
        })
        self.local_iter.add_(1)
        return dict(log_vars=log_vars, num_samples=len(batch['img_metas']))


@SEGMENTORS.register_module()
class FairSourceOnly(FairUDAAdapter):

    def train_step(self, batch, optimizer, **kwargs):
        segmentor = optimizer['segmentor']
        segmentor.zero_grad()
        _, _, logits = self._features_logits(batch['img'])
        labels = self._labels(batch)
        valid = self._valid(batch, 'source_valid_mask')
        loss = self._segmentation_loss(logits, labels, valid)
        loss.backward()
        segmentor.step()
        return self._finish({'loss_source': loss}, batch)


@SEGMENTORS.register_module()
class FairDAN(FairUDAAdapter):

    def train_step(self, batch, optimizer, **kwargs):
        segmentor = optimizer['segmentor']
        segmentor.zero_grad()
        source_features, source_prelogit, source_logits = self._features_logits(batch['img'])
        target_features, target_prelogit, _ = self._features_logits(batch['target_img'])
        labels = self._labels(batch)
        valid = self._valid(batch, 'source_valid_mask')
        source_loss = self._segmentation_loss(source_logits, labels, valid)
        kernels = self.algorithm.get(
            'kernel_multipliers', (0.5, 1.0, 2.0, 4.0, 8.0))
        stage_mmd = linear_mk_mmd(
            F.adaptive_avg_pool2d(source_features[-1], 1).flatten(1),
            F.adaptive_avg_pool2d(target_features[-1], 1).flatten(1), kernels)
        decoder_mmd = linear_mk_mmd(
            F.adaptive_avg_pool2d(source_prelogit, 1).flatten(1),
            F.adaptive_avg_pool2d(target_prelogit, 1).flatten(1), kernels)
        mmd = 0.5 * (stage_mmd + decoder_mmd)
        total = source_loss + float(
            self.algorithm.get('adaptation_loss_weight', 1.0)) * mmd
        total.backward()
        segmentor.step()
        return self._finish({
            'loss_source': source_loss,
            'loss_mk_mmd': mmd,
        }, batch)


@SEGMENTORS.register_module()
class FairDANN(FairUDAAdapter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.algorithm.get('discriminator_hidden_channels', (1024, 1024))
        feature_channels = int(self.algorithm.get('feature_channels', 512))
        dropout = float(self.algorithm.get('discriminator_dropout', 0.5))
        domain_classes = int(self.algorithm.get('domain_classes', 2))
        self.domain_classifier = nn.Sequential(
            nn.Linear(feature_channels, hidden[0]), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden[1], domain_classes),
        )

    def train_step(self, batch, optimizer, **kwargs):
        segmentor = optimizer['segmentor']
        segmentor.zero_grad()
        source_features, _, source_logits = self._features_logits(batch['img'])
        target_features, _, _ = self._features_logits(batch['target_img'])
        labels = self._labels(batch)
        valid = self._valid(batch, 'source_valid_mask')
        source_loss = self._segmentation_loss(source_logits, labels, valid)
        source_pool = F.adaptive_avg_pool2d(source_features[-1], 1).flatten(1)
        target_pool = F.adaptive_avg_pool2d(target_features[-1], 1).flatten(1)
        coefficient = grl_coefficient(
            self.local_iter.item(), self.algorithm.get('max_iterations', 20000),
            self.algorithm.get('grl_gamma', 10.0))
        feature = torch.cat([source_pool, target_pool])
        domain_logits = self.domain_classifier(
            GradientReversal.apply(feature, coefficient))
        domain_labels = torch.cat([
            torch.zeros(source_pool.shape[0], device=feature.device, dtype=torch.long),
            torch.ones(target_pool.shape[0], device=feature.device, dtype=torch.long),
        ])
        domain_loss = F.cross_entropy(domain_logits, domain_labels)
        total = source_loss + float(
            self.algorithm.get('adaptation_loss_weight', 1.0)) * domain_loss
        total.backward()
        segmentor.step()
        return self._finish({
            'loss_source': source_loss,
            'loss_domain': domain_loss,
            'grl_coefficient': source_loss.new_tensor(coefficient),
        }, batch)


class FairOutputAdversarial(FairUDAAdapter):

    def __init__(self, *args, entropy_input=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.entropy_input = entropy_input
        self.auxiliary_head = AuxiliarySegHead(
            in_channels=int(self.algorithm.get('auxiliary_feature_channels', 320)),
            channels=int(self.algorithm.get('auxiliary_channels', 256)),
            num_classes=self.num_classes)
        self.discriminator_main = OutputDiscriminator(self.num_classes)
        self.discriminator_aux = OutputDiscriminator(self.num_classes)

    def discriminator_modules(self):
        return [self.discriminator_main, self.discriminator_aux]

    def _adversarial_input(self, logits):
        if self.entropy_input:
            return normalized_self_information(
                logits,
                epsilon=float(self.algorithm.get('entropy_epsilon', 1e-6)))
        return torch.softmax(logits, dim=1)

    def _main_aux(self, image):
        features, _, main = self._features_logits(image)
        aux = resize(
            self.auxiliary_head(features[2]), image.shape[2:],
            mode='bilinear', align_corners=False)
        return main, aux

    def train_step(self, batch, optimizer, **kwargs):
        segmentor = optimizer['segmentor']
        discriminator = optimizer['discriminator']
        discriminators = self.discriminator_modules()

        segmentor.zero_grad()
        self._set_requires_grad(discriminators, False)
        source_main, source_aux = self._main_aux(batch['img'])
        target_main, target_aux = self._main_aux(batch['target_img'])
        labels = self._labels(batch)
        valid = self._valid(batch, 'source_valid_mask')
        source_main_loss = self._segmentation_loss(source_main, labels, valid)
        source_aux_loss = self._segmentation_loss(source_aux, labels, valid)
        adversarial_main = self._domain_loss(
            self.discriminator_main(self._adversarial_input(target_main)), True)
        adversarial_aux = self._domain_loss(
            self.discriminator_aux(self._adversarial_input(target_aux)), True)
        source_weights = self.algorithm.get(
            'source_loss_weights', dict(main=1.0, auxiliary=0.1))
        adversarial_weights = self.algorithm.get(
            'adversarial_loss_weights', dict(main=0.001, auxiliary=0.0002))
        generator_loss = (
            float(source_weights.get('main', 1.0)) * source_main_loss +
            float(source_weights.get('auxiliary', 0.1)) * source_aux_loss +
            float(adversarial_weights.get('main', 0.001)) * adversarial_main +
            float(adversarial_weights.get('auxiliary', 0.0002)) * adversarial_aux)
        generator_loss.backward()
        segmentor.step()

        discriminator.zero_grad()
        self._set_requires_grad(discriminators, True)
        discriminator_loss = 0.5 * (
            self._domain_loss(self.discriminator_main(
                self._adversarial_input(source_main.detach())), True) +
            self._domain_loss(self.discriminator_main(
                self._adversarial_input(target_main.detach())), False) +
            self._domain_loss(self.discriminator_aux(
                self._adversarial_input(source_aux.detach())), True) +
            self._domain_loss(self.discriminator_aux(
                self._adversarial_input(target_aux.detach())), False)
        )
        discriminator_loss.backward()
        discriminator.step()
        return self._finish({
            'loss_source_main': source_main_loss,
            'loss_source_aux': float(
                source_weights.get('auxiliary', 0.1)) * source_aux_loss,
            'loss_generator_adversarial': (
                float(adversarial_weights.get('main', 0.001)) * adversarial_main +
                float(adversarial_weights.get('auxiliary', 0.0002)) * adversarial_aux),
            'loss_discriminator': discriminator_loss,
        }, batch)


@SEGMENTORS.register_module()
class FairAdvEnt(FairOutputAdversarial):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, entropy_input=True, **kwargs)


@SEGMENTORS.register_module()
class FairAdaptSegNet(FairOutputAdversarial):
    pass


@SEGMENTORS.register_module()
class FairCLAN(FairUDAAdapter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.second_head = deepcopy(self.student.decode_head)
        self.discriminator = OutputDiscriminator(self.num_classes)
        self.register_buffer('second_head_initialized',
                             torch.zeros((), dtype=torch.bool))

    def init_weights(self):
        super().init_weights()
        self.second_head.init_weights()

    def discriminator_modules(self):
        return [self.discriminator]

    def encode_decode(self, img, img_metas):
        features = self.student.extract_feat(img)
        first = self.student.decode_head.forward(features)
        second = self.second_head.forward(features)
        return resize(
            first + second, img.shape[2:], mode='bilinear', align_corners=False)

    def _two_logits(self, image):
        features = self.student.extract_feat(image)
        first = resize(self.student.decode_head(features), image.shape[2:],
                       mode='bilinear', align_corners=False)
        second = resize(self.second_head(features), image.shape[2:],
                        mode='bilinear', align_corners=False)
        return first, second

    def train_step(self, batch, optimizer, **kwargs):
        if not bool(self.second_head_initialized.item()):
            # A Source Only checkpoint contains the common first head only.
            self.second_head.load_state_dict(self.student.decode_head.state_dict())
            self.second_head_initialized.fill_(True)
        segmentor = optimizer['segmentor']
        discriminator_optimizer = optimizer['discriminator']
        iteration = int(self.local_iter.item())
        max_iterations = int(self.algorithm.get('max_iterations', 20000))
        preheat = int(self.algorithm.get('preheat_iters', 1000))
        damping = (1.0 - min(iteration / max_iterations, 1.0)) ** float(
            self.algorithm.get('damping_power', 0.9))
        adversarial_weight = float(
            self.algorithm.get('adversarial_loss_weight', 0.001))
        head_weight = float(
            self.algorithm.get('head_parameter_cosine_weight', 0.01))
        local_scale = float(self.algorithm.get('local_weight_scale', 40.0))
        epsilon = float(self.algorithm.get('discrepancy_threshold', 0.4))

        segmentor.zero_grad()
        self._set_requires_grad([self.discriminator], False)
        source_first, source_second = self._two_logits(batch['img'])
        target_first, target_second = self._two_logits(batch['target_img'])
        labels = self._labels(batch)
        valid = self._valid(batch, 'source_valid_mask')
        source_loss = (
            self._segmentation_loss(source_first, labels, valid) +
            self._segmentation_loss(source_second, labels, valid))
        target_probability_a = torch.softmax(target_first, dim=1)
        target_probability_b = torch.softmax(target_second, dim=1)
        discrepancy = cosine_discrepancy_map(
            target_probability_a, target_probability_b)
        target_probability = torch.softmax(target_first + target_second, dim=1)
        adversarial_logits = self.discriminator(target_probability)
        weight = resize(discrepancy, adversarial_logits.shape[2:], mode='bilinear',
                        align_corners=False)
        base_adv = F.binary_cross_entropy_with_logits(
            adversarial_logits, torch.zeros_like(adversarial_logits), reduction='none')
        if iteration >= preheat:
            local_weight = torch.where(
                weight >= epsilon, weight, torch.zeros_like(weight))
            base_adv = base_adv * (1.0 + local_scale * local_weight)
        adversarial_loss = base_adv.mean()
        discrepancy_loss = parameter_cosine_loss(
            self.student.decode_head, self.second_head)
        generator_loss = (
            source_loss + damping * adversarial_weight * adversarial_loss +
            damping * 2.0 * head_weight * discrepancy_loss)
        generator_loss.backward()
        segmentor.step()

        discriminator_optimizer.zero_grad()
        self._set_requires_grad([self.discriminator], True)
        source_probability = torch.softmax(
            source_first.detach() + source_second.detach(), dim=1)
        target_probability = target_probability.detach()
        discriminator_loss = 0.5 * (
            self._domain_loss(self.discriminator(source_probability), True) +
            self._domain_loss(self.discriminator(target_probability), False))
        discriminator_loss.backward()
        discriminator_optimizer.step()
        return self._finish({
            'loss_source': source_loss,
            'loss_adversarial': damping * adversarial_weight * adversarial_loss,
            'loss_head_discrepancy': damping * 2.0 * head_weight * discrepancy_loss,
            'loss_discriminator': discriminator_loss,
            'mean_discrepancy': discrepancy.mean(),
            'preheat_active': source_loss.new_tensor(float(iteration < preheat)),
            'damping': source_loss.new_tensor(damping),
        }, batch)


class PrototypeAdapter(FairUDAAdapter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        dimension = int(self.algorithm.get('projection_channels', 256))
        decoder_channels = int(self.algorithm.get('decoder_channels', 256))
        self.feature_projection = nn.Conv2d(decoder_channels, dimension, 1)
        self.register_buffer('feature_prototypes', torch.zeros(self.num_classes, dimension))
        self.register_buffer('output_prototypes', torch.eye(self.num_classes))
        self.register_buffer('prototype_seen', torch.zeros(self.num_classes, dtype=torch.bool))
        self.register_buffer('output_prototype_seen',
                             torch.zeros(self.num_classes, dtype=torch.bool))
        self.register_buffer('feature_prototype_amount',
                             torch.zeros(self.num_classes))
        self.register_buffer('output_prototype_amount',
                             torch.zeros(self.num_classes))

    @torch.no_grad()
    def _update_bank(self, bank, seen, features, labels, momentum=0.9):
        for class_index in range(self.num_classes):
            mask = labels.eq(class_index)
            if not mask.any():
                continue
            vector = features[mask].mean(dim=0)
            if not seen[class_index]:
                bank[class_index].copy_(vector)
                seen[class_index] = True
            else:
                bank[class_index].mul_(momentum).add_(vector, alpha=1.0 - momentum)

    @torch.no_grad()
    def _update_prototypes(self, features, labels, momentum=0.9):
        self._update_bank(self.feature_prototypes, self.prototype_seen,
                          features, labels, momentum)

    @torch.no_grad()
    def _update_output_prototypes(self, outputs, labels, momentum=0.9):
        self._update_bank(self.output_prototypes, self.output_prototype_seen,
                          outputs, labels, momentum)

    @torch.no_grad()
    def _accumulate_bank(self, bank, amounts, features, labels):
        """Pixel-count-weighted estimator used by the main ProCA code."""
        for class_index in range(self.num_classes):
            mask = labels.eq(class_index)
            count = int(mask.sum().item())
            if not count:
                continue
            vector = features[mask].mean(dim=0)
            old = amounts[class_index]
            weight = float(count) / (float(old.item()) + float(count))
            bank[class_index].mul_(1.0 - weight).add_(vector, alpha=weight)
            amounts[class_index].add_(float(count))

    @staticmethod
    def _flatten_feature(feature, labels):
        feature = feature.permute(0, 2, 3, 1)
        return feature.reshape(-1, feature.shape[-1]), labels.reshape(-1)


@SEGMENTORS.register_module()
class FairProCA(PrototypeAdapter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer(
            'source_prototypes_initialized',
            torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def reset_source_prototypes(self):
        self.feature_prototypes.zero_()
        self.output_prototypes.zero_()
        self.feature_prototype_amount.zero_()
        self.output_prototype_amount.zero_()
        self.prototype_seen.zero_()
        self.output_prototype_seen.zero_()
        self.source_prototypes_initialized.zero_()

    @torch.no_grad()
    def accumulate_source_prototypes(self, image, labels, valid):
        """Accumulate the source-only initialization used by main ProCA."""
        _, source_prelogit, source_logits = self._features_logits(image)
        source_feature = self.feature_projection(source_prelogit)
        size = source_feature.shape[2:]
        source_labels = F.interpolate(
            labels[:, None].float(), size=size,
            mode='nearest').squeeze(1).long()
        source_valid = F.interpolate(
            valid[:, None].float(), size=size,
            mode='nearest').squeeze(1).bool()
        source_labels[~source_valid] = self.ignore_index
        source_flat, source_label_flat = self._flatten_feature(
            source_feature, source_labels)
        source_output = resize(
            source_logits, size, mode='bilinear', align_corners=False)
        source_output = source_output.permute(0, 2, 3, 1).reshape(
            -1, self.num_classes)
        self._accumulate_bank(
            self.feature_prototypes, self.feature_prototype_amount,
            source_flat, source_label_flat)
        self._accumulate_bank(
            self.output_prototypes, self.output_prototype_amount,
            source_output, source_label_flat)

    @torch.no_grad()
    def finalize_source_prototypes(self):
        if not bool(self.feature_prototype_amount.gt(0).any().item()):
            raise RuntimeError('ProCA source prototype initialization is empty.')
        if not bool(self.output_prototype_amount.gt(0).any().item()):
            raise RuntimeError('ProCA output prototype initialization is empty.')
        self.prototype_seen.copy_(self.feature_prototype_amount.gt(0))
        self.output_prototype_seen.copy_(self.output_prototype_amount.gt(0))
        self.source_prototypes_initialized.fill_(True)

    def train_step(self, batch, optimizer, **kwargs):
        if (self.algorithm.get('require_source_prototype_initialization', False)
                and not bool(self.source_prototypes_initialized.item())):
            raise RuntimeError(
                'FairProCA requires a full source prototype scan before '
                'adaptation.')
        segmentor = optimizer['segmentor']
        segmentor.zero_grad()
        _, source_prelogit, source_logits = self._features_logits(batch['img'])
        with torch.no_grad():
            _, _, target_weak_logits = self._features_logits(
                batch['target_img'])
        target_strong = batch.get('target_img_strong', batch['target_img'])
        _, target_prelogit, target_logits = self._features_logits(target_strong)
        labels = self._labels(batch)
        valid = self._valid(batch, 'source_valid_mask')
        source_loss = self._segmentation_loss(source_logits, labels, valid)

        source_feature = self.feature_projection(source_prelogit)
        target_feature = self.feature_projection(target_prelogit)
        size = source_feature.shape[2:]
        source_labels = F.interpolate(labels[:, None].float(), size=size,
                                      mode='nearest').squeeze(1).long()
        source_valid = F.interpolate(valid[:, None].float(), size=size,
                                     mode='nearest').squeeze(1).bool()
        source_labels[~source_valid] = 255
        target_probability = torch.softmax(resize(
            target_weak_logits, size, mode='bilinear', align_corners=False),
            dim=1)
        confidence, target_labels = target_probability.max(dim=1)
        keep = classwise_top_fraction_mask(
            confidence, target_labels,
            self.algorithm.get('threshold_percent', 0.6),
            minimum=self.algorithm.get('delta', 0.9))
        target_valid = F.interpolate(
            self._valid(batch, 'target_valid_mask')[:, None].float(),
            size=size, mode='nearest').squeeze(1).bool()
        keep &= target_valid
        target_labels[~keep] = 255

        source_flat, source_label_flat = self._flatten_feature(
            source_feature, source_labels)
        target_flat, target_label_flat = self._flatten_feature(
            target_feature, target_labels)
        source_output = resize(source_logits, size, mode='bilinear', align_corners=False)
        source_output = source_output.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
        target_output = resize(target_logits, size, mode='bilinear', align_corners=False)
        target_output = target_output.permute(0, 2, 3, 1).reshape(-1, self.num_classes)
        self._accumulate_bank(
            self.feature_prototypes, self.feature_prototype_amount,
            source_flat.detach(), source_label_flat)
        self._accumulate_bank(
            self.feature_prototypes, self.feature_prototype_amount,
            target_flat.detach(), target_label_flat)
        self._accumulate_bank(
            self.output_prototypes, self.output_prototype_amount,
            source_output.detach(), source_label_flat)
        self._accumulate_bank(
            self.output_prototypes, self.output_prototype_amount,
            target_output.detach(), target_label_flat)
        temperature = float(self.algorithm.get('temperature', 50.0))
        feature_loss = (
            prototype_contrastive_loss(source_flat, source_label_flat,
                                       self.feature_prototypes, temperature) +
            prototype_contrastive_loss(target_flat, target_label_flat,
                                       self.feature_prototypes, temperature))
        output_loss = (
            prototype_contrastive_loss(source_output, source_label_flat,
                                       self.output_prototypes, temperature) +
            prototype_contrastive_loss(target_output, target_label_flat,
                                       self.output_prototypes, temperature))
        feature_weight = float(self.algorithm.get('feature_loss_weight', 1.0))
        output_weight = float(self.algorithm.get('output_loss_weight', 1.0))
        total = source_loss + feature_weight * feature_loss + output_weight * output_loss
        total.backward()
        segmentor.step()
        return self._finish({
            'loss_source': source_loss,
            'loss_feature_prototype': feature_weight * feature_loss,
            'loss_output_prototype': output_weight * output_loss,
            'target_prototype_keep_fraction': keep.float().mean(),
            'source_prototypes_initialized': source_loss.new_tensor(
                float(self.source_prototypes_initialized.item())),
        }, batch)


@SEGMENTORS.register_module()
class FairProDA(PrototypeAdapter):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = deepcopy(self.student)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.register_buffer('teacher_initialized',
                             torch.zeros((), dtype=torch.bool))

    def init_weights(self):
        super().init_weights()
        self.teacher.load_state_dict(self.student.state_dict())

    @torch.no_grad()
    def _update_teacher(self, momentum=0.999):
        for teacher, student in zip(self.teacher.parameters(), self.student.parameters()):
            teacher.mul_(momentum).add_(student, alpha=1.0 - momentum)
        for teacher, student in zip(self.teacher.buffers(), self.student.buffers()):
            teacher.copy_(student)

    def train_step(self, batch, optimizer, **kwargs):
        if not bool(self.teacher_initialized.item()):
            # Synchronize after the per-seed Source Only checkpoint is loaded.
            self.teacher.load_state_dict(self.student.state_dict())
            self.teacher_initialized.fill_(True)
        segmentor = optimizer['segmentor']
        segmentor.zero_grad()
        iteration = int(self.local_iter.item())
        stage_boundaries = self.algorithm.get('stages', ())
        configured_stage1_end = (
            stage_boundaries[0].get('end_iter', 10000)
            if stage_boundaries else 10000)
        configured_stage2_end = (
            stage_boundaries[1].get('end_iter', 15000)
            if len(stage_boundaries) > 1 else 15000)
        stage1_end = int(self.algorithm.get(
            'stage1_end', configured_stage1_end))
        stage2_end = int(self.algorithm.get(
            'stage2_end', configured_stage2_end))
        strong = batch.get('target_img_strong', batch['target_img'])
        _, source_prelogit, source_logits = self._features_logits(batch['img'])
        _, target_prelogit, target_logits = self._features_logits(strong)
        labels = self._labels(batch)
        valid = self._valid(batch, 'source_valid_mask')
        source_loss = self._segmentation_loss(source_logits, labels, valid)

        self.teacher.eval()
        with torch.no_grad():
            teacher_logits = self.teacher.encode_decode(
                batch['target_img'], batch['target_img_metas'])
            teacher_probability = torch.softmax(teacher_logits, dim=1)
            cache_available = batch.get('target_pseudo_available')
            use_cache = (
                cache_available is not None and
                bool(cache_available.bool().all().item()))
            if use_cache:
                base_probability = batch['target_pseudo_soft'].float()
                base_probability = base_probability / base_probability.sum(
                    dim=1, keepdim=True).clamp_min(1e-6)
                base_pseudo = batch['target_pseudo_hard'].squeeze(1).long()
            else:
                base_probability = teacher_probability
                _, base_pseudo = base_probability.max(dim=1)

        feature = self.feature_projection(target_prelogit)
        size = feature.shape[2:]
        probability_small = F.interpolate(
            base_probability, size=size, mode='bilinear', align_corners=False)
        probability_small = probability_small / probability_small.sum(
            dim=1, keepdim=True).clamp_min(1e-6)
        raw_pseudo_small = F.interpolate(
            base_pseudo[:, None].float(), size=size,
            mode='nearest').squeeze(1).long()
        raw_confidence_small = probability_small.max(dim=1).values
        threshold = float(self.algorithm.get(
            'pseudo_label_confidence_threshold', 0.95))
        if iteration >= stage2_end:
            threshold = float(self.algorithm.get(
                'refinement_confidence_threshold', threshold))
        raw_pseudo_small[raw_confidence_small < threshold] = 255

        # ProDA prototype likelihood rectifies the cached/teacher soft labels.
        if bool(self.prototype_seen.any().item()):
            normalized_feature = F.normalize(feature, dim=1)
            normalized_prototype = F.normalize(self.feature_prototypes, dim=1)
            similarity = torch.einsum(
                'bdhw,cd->bchw', normalized_feature, normalized_prototype)
            similarity[:, ~self.prototype_seen] = -1e4
            likelihood = torch.softmax(
                similarity / float(self.algorithm.get(
                    'prototype_temperature', 1.0)), dim=1)
            corrected_probability = probability_small * likelihood
            corrected_probability = corrected_probability / corrected_probability.sum(
                dim=1, keepdim=True).clamp_min(1e-6)
        else:
            corrected_probability = probability_small
        corrected_confidence, pseudo_small = corrected_probability.max(dim=1)
        pseudo_small[corrected_confidence < threshold] = 255
        pseudo = F.interpolate(
            pseudo_small[:, None].float(), size=target_logits.shape[2:],
            mode='nearest').squeeze(1).long()
        feature_flat, pseudo_flat = self._flatten_feature(feature, pseudo_small)
        self._update_prototypes(
            feature_flat.detach(), pseudo_flat,
            float(self.algorithm.get('prototype_momentum', 0.999)))

        target_valid = self._valid(batch, 'target_valid_mask')
        target_loss = self._segmentation_loss(
            target_logits, pseudo, target_valid)
        rce_loss = reverse_cross_entropy(target_logits, pseudo)
        prototype_loss = prototype_contrastive_loss(
            feature_flat, pseudo_flat, self.feature_prototypes, 1.0)
        if iteration < stage1_end:
            stage_loss = (
                float(self.algorithm.get('rce_alpha', 0.1)) * target_loss +
                float(self.algorithm.get('rce_beta', 1.0)) * rce_loss +
                float(self.algorithm.get('proto_consistency_weight', 10.0)) *
                prototype_loss)
            stage = 1.0
        else:
            student_probability = torch.log_softmax(target_logits, dim=1)
            distillation_map = F.kl_div(
                student_probability, base_probability.detach(),
                reduction='none').sum(dim=1)
            distillation = (
                (distillation_map * target_valid.float()).sum() /
                target_valid.sum().clamp_min(1))
            stage_loss = (
                float(self.algorithm.get('strong_pseudo_weight', 1.0)) *
                target_loss +
                float(self.algorithm.get('distillation_weight', 1.0)) *
                distillation)
            if iteration < stage2_end:
                stage = 2.0
            else:
                stage_loss = stage_loss + (
                    float(self.algorithm.get('rce_alpha', 0.1)) * target_loss +
                    float(self.algorithm.get('rce_beta', 1.0)) * rce_loss +
                    float(self.algorithm.get(
                        'refinement_prototype_weight', 1.0)) * prototype_loss)
                stage = 3.0
        total = source_loss + stage_loss
        total.backward()
        segmentor.step()
        if iteration < stage1_end or iteration >= stage2_end:
            self._update_teacher(float(self.algorithm.get('ema_momentum', 0.999)))
        return self._finish({
            'loss_source': source_loss,
            'loss_target_stage': stage_loss,
            'metric_prototype': prototype_loss,
            'metric_reverse_ce': rce_loss,
            'pseudo_valid_fraction': pseudo.ne(255).float().mean(),
            'pseudo_cache_used': source_loss.new_tensor(float(use_cache)),
            'stage': source_loss.new_tensor(stage),
        }, batch)
