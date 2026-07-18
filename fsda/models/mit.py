# The MiT architecture is derived from SegFormer and is distributed under
# the NVIDIA Source Code License in licenses/SEGFORMER_LICENSE.

import math
import warnings

import torch
import torch.nn as nn
from mmcv.runner import BaseModule, _load_checkpoint
from mmseg.models.builder import BACKBONES
from mmseg.utils import get_root_logger
from timm.models.layers import DropPath, to_2tuple, trunc_normal_


class DepthwiseMLPConv(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=True,
        )

    def forward(self, tokens, height, width):
        batch, _, channels = tokens.shape
        feature = tokens.transpose(1, 2).reshape(
            batch, channels, height, width)
        feature = self.conv(feature)
        return feature.flatten(2).transpose(1, 2).contiguous()


class MixFFN(nn.Module):

    def __init__(self, channels, expansion=4, drop=0.0):
        super().__init__()
        hidden_channels = int(channels * expansion)
        self.fc1 = nn.Linear(channels, hidden_channels)
        self.spatial = DepthwiseMLPConv(hidden_channels)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_channels, channels)
        self.dropout = nn.Dropout(drop)

    def forward(self, tokens, height, width):
        tokens = self.fc1(tokens)
        tokens = self.spatial(tokens, height, width)
        tokens = self.activation(tokens)
        tokens = self.dropout(tokens)
        tokens = self.fc2(tokens)
        return self.dropout(tokens)


class EfficientSelfAttention(nn.Module):

    def __init__(
        self,
        channels,
        num_heads,
        qkv_bias=True,
        attention_drop=0.0,
        projection_drop=0.0,
        spatial_reduction=1,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError('channels must be divisible by num_heads.')
        self.channels = channels
        self.num_heads = num_heads
        self.scale = (channels // num_heads)**-0.5
        self.query = nn.Linear(channels, channels, bias=qkv_bias)
        self.key_value = nn.Linear(channels, channels * 2, bias=qkv_bias)
        self.attention_dropout = nn.Dropout(attention_drop)
        self.projection = nn.Linear(channels, channels)
        self.projection_dropout = nn.Dropout(projection_drop)
        self.spatial_reduction = spatial_reduction
        if spatial_reduction > 1:
            self.reduction = nn.Conv2d(
                channels,
                channels,
                kernel_size=spatial_reduction,
                stride=spatial_reduction,
            )
            self.reduction_norm = nn.LayerNorm(channels)

    def forward(self, tokens, height, width):
        batch, count, channels = tokens.shape
        query = self.query(tokens).reshape(
            batch,
            count,
            self.num_heads,
            channels // self.num_heads,
        ).permute(0, 2, 1, 3)

        key_value_input = tokens
        if self.spatial_reduction > 1:
            key_value_input = tokens.transpose(1, 2).reshape(
                batch, channels, height, width)
            key_value_input = self.reduction(key_value_input)
            key_value_input = key_value_input.flatten(2).transpose(1, 2)
            key_value_input = self.reduction_norm(key_value_input)

        key_value = self.key_value(key_value_input).reshape(
            batch,
            -1,
            2,
            self.num_heads,
            channels // self.num_heads,
        ).permute(2, 0, 3, 1, 4)
        key, value = key_value[0], key_value[1]

        attention = (query @ key.transpose(-2, -1)) * self.scale
        attention = self.attention_dropout(attention.softmax(dim=-1))
        output = (attention @ value).transpose(1, 2).reshape(
            batch, count, channels)
        output = self.projection(output)
        return self.projection_dropout(output)


class TransformerBlock(nn.Module):

    def __init__(
        self,
        channels,
        num_heads,
        expansion,
        spatial_reduction,
        drop=0.0,
        attention_drop=0.0,
        drop_path=0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attention = EfficientSelfAttention(
            channels,
            num_heads,
            qkv_bias=True,
            attention_drop=attention_drop,
            projection_drop=drop,
            spatial_reduction=spatial_reduction,
        )
        self.drop_path = (
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity())
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        self.ffn = MixFFN(channels, expansion, drop)

    def forward(self, tokens, height, width):
        tokens = tokens + self.drop_path(
            self.attention(self.norm1(tokens), height, width))
        tokens = tokens + self.drop_path(
            self.ffn(self.norm2(tokens), height, width))
        return tokens


class OverlapPatchEmbedding(nn.Module):

    def __init__(
        self,
        image_size,
        patch_size,
        stride,
        in_channels,
        out_channels,
    ):
        super().__init__()
        image_size = to_2tuple(image_size)
        patch_size = to_2tuple(patch_size)
        self.image_size = image_size
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=patch_size,
            stride=stride,
            padding=(patch_size[0] // 2, patch_size[1] // 2),
        )
        self.norm = nn.LayerNorm(out_channels, eps=1e-6)

    def forward(self, image):
        feature = self.proj(image)
        _, _, height, width = feature.shape
        tokens = feature.flatten(2).transpose(1, 2)
        return self.norm(tokens), height, width


@BACKBONES.register_module()
class MiTB5(BaseModule):

    def __init__(
        self,
        in_channels=10,
        image_size=256,
        drop_rate=0.0,
        attention_drop_rate=0.0,
        drop_path_rate=0.1,
        pretrained=None,
        init_cfg=None,
        style=None,
    ):
        super().__init__(init_cfg)
        if init_cfg is not None and pretrained is not None:
            raise ValueError('init_cfg and pretrained are mutually exclusive.')
        if pretrained is not None and not isinstance(pretrained, str):
            raise TypeError('pretrained must be a path or None.')
        if style is not None:
            warnings.warn('style is ignored by MiTB5.')

        self.in_channels = int(in_channels)
        self.pretrained = pretrained
        channels = (64, 128, 320, 512)
        depths = (3, 6, 40, 3)
        heads = (1, 2, 5, 8)
        reductions = (8, 4, 2, 1)

        self.patch_embeddings = nn.ModuleList([
            OverlapPatchEmbedding(
                image_size,
                7,
                4,
                self.in_channels,
                channels[0],
            ),
            OverlapPatchEmbedding(
                image_size // 4,
                3,
                2,
                channels[0],
                channels[1],
            ),
            OverlapPatchEmbedding(
                image_size // 8,
                3,
                2,
                channels[1],
                channels[2],
            ),
            OverlapPatchEmbedding(
                image_size // 16,
                3,
                2,
                channels[2],
                channels[3],
            ),
        ])

        drop_paths = torch.linspace(
            0, drop_path_rate, sum(depths)).tolist()
        cursor = 0
        self.stages = nn.ModuleList()
        self.stage_norms = nn.ModuleList()
        for channel, depth, head, reduction in zip(
                channels, depths, heads, reductions):
            blocks = []
            for block_index in range(depth):
                blocks.append(
                    TransformerBlock(
                        channel,
                        head,
                        expansion=4,
                        spatial_reduction=reduction,
                        drop=drop_rate,
                        attention_drop=attention_drop_rate,
                        drop_path=drop_paths[cursor + block_index],
                    ))
            cursor += depth
            self.stages.append(nn.ModuleList(blocks))
            self.stage_norms.append(nn.LayerNorm(channel, eps=1e-6))

    @staticmethod
    def _initialize_layer(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Conv2d):
            fan_out = (
                module.kernel_size[0] *
                module.kernel_size[1] *
                module.out_channels
            )
            fan_out //= module.groups
            module.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _translate_pretrained_keys(state_dict):
        translated = {}
        stage_names = {
            'patch_embed1': 'patch_embeddings.0',
            'patch_embed2': 'patch_embeddings.1',
            'patch_embed3': 'patch_embeddings.2',
            'patch_embed4': 'patch_embeddings.3',
            'block1': 'stages.0',
            'block2': 'stages.1',
            'block3': 'stages.2',
            'block4': 'stages.3',
            'norm1': 'stage_norms.0',
            'norm2': 'stage_norms.1',
            'norm3': 'stage_norms.2',
            'norm4': 'stage_norms.3',
        }
        inner_names = {
            '.attn.q.': '.attention.query.',
            '.attn.kv.': '.attention.key_value.',
            '.attn.proj.': '.attention.projection.',
            '.attn.sr.': '.attention.reduction.',
            '.attn.norm.': '.attention.reduction_norm.',
            '.mlp.fc1.': '.ffn.fc1.',
            '.mlp.dwconv.dwconv.': '.ffn.spatial.conv.',
            '.mlp.fc2.': '.ffn.fc2.',
        }
        for key, value in state_dict.items():
            if key.startswith('module.'):
                key = key[len('module.'):]
            if key.startswith('backbone.'):
                key = key[len('backbone.'):]
            for old, new in stage_names.items():
                if key == old or key.startswith(old + '.'):
                    key = new + key[len(old):]
                    break
            for old, new in inner_names.items():
                key = key.replace(old, new)
            translated[key] = value
        return translated

    def _expand_input_weights(self, state_dict):
        key = 'patch_embeddings.0.proj.weight'
        weight = state_dict.get(key)
        if weight is None or weight.shape[1] == self.in_channels:
            return
        if weight.shape[1] != 3:
            raise ValueError(
                f'Cannot expand pretrained input weights with '
                f'{weight.shape[1]} channels.')
        state_dict[key] = (
            weight.sum(dim=1, keepdim=True)
            .repeat(1, self.in_channels, 1, 1)
            / float(self.in_channels)
        )

    def init_weights(self):
        logger = get_root_logger()
        self.apply(self._initialize_layer)
        if self.pretrained is None:
            logger.info('MiTB5 initialized from scratch.')
            return

        checkpoint = _load_checkpoint(
            self.pretrained, logger=logger, map_location='cpu')
        if 'state_dict' in checkpoint:
            checkpoint = checkpoint['state_dict']
        elif 'model' in checkpoint:
            checkpoint = checkpoint['model']
        state_dict = self._translate_pretrained_keys(checkpoint)
        self._expand_input_weights(state_dict)
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        logger.info(
            f'Loaded MiTB5 weights with {len(missing)} missing and '
            f'{len(unexpected)} unexpected keys.')

    def forward(self, image):
        batch = image.shape[0]
        outputs = []
        feature = image
        for embedding, blocks, norm in zip(
                self.patch_embeddings, self.stages, self.stage_norms):
            tokens, height, width = embedding(feature)
            for block in blocks:
                tokens = block(tokens, height, width)
            tokens = norm(tokens)
            feature = tokens.reshape(
                batch, height, width, -1).permute(
                    0, 3, 1, 2).contiguous()
            outputs.append(feature)
        return outputs
