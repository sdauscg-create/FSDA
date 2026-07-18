import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmseg.models.builder import HEADS
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.ops import resize


class LinearProjection(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.projection = nn.Linear(in_channels, out_channels)

    def forward(self, feature):
        batch, channels, height, width = feature.shape
        feature = feature.flatten(2).transpose(1, 2)
        feature = self.projection(feature)
        return feature.transpose(1, 2).reshape(
            batch, -1, height, width).contiguous()


class MultiScaleContextBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        channels,
        dilations,
        norm_cfg,
        act_cfg,
    ):
        super().__init__()
        branches = []
        for dilation in dilations:
            if dilation == 1:
                branch = ConvModule(
                    in_channels,
                    channels,
                    kernel_size=1,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                )
            else:
                branch = DepthwiseSeparableConvModule(
                    in_channels,
                    channels,
                    kernel_size=3,
                    dilation=dilation,
                    padding=dilation,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                )
            branches.append(branch)
        self.branches = nn.ModuleList(branches)
        self.fuse = ConvModule(
            len(dilations) * channels,
            channels,
            kernel_size=3,
            padding=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

    def forward(self, feature):
        return self.fuse(torch.cat(
            [branch(feature) for branch in self.branches], dim=1))


@HEADS.register_module()
class FSDAHead(BaseDecodeHead):

    def __init__(
        self,
        embed_dims=256,
        dilations=(1, 6, 12, 18),
        **kwargs,
    ):
        super().__init__(input_transform='multiple_select', **kwargs)
        if isinstance(embed_dims, int):
            embed_dims = [embed_dims] * len(self.in_channels)
        if len(embed_dims) != len(self.in_channels):
            raise ValueError('embed_dims must match the number of inputs.')
        self.projections = nn.ModuleList([
            LinearProjection(in_channels, out_channels)
            for in_channels, out_channels in zip(
                self.in_channels, embed_dims)
        ])
        self.context = MultiScaleContextBlock(
            sum(embed_dims),
            self.channels,
            dilations,
            self.norm_cfg,
            self.act_cfg,
        )

    def forward_features(self, inputs):
        features = self._transform_inputs(inputs)
        output_size = features[0].shape[2:]
        projected = []
        for projection, feature in zip(self.projections, features):
            feature = projection(feature)
            if feature.shape[2:] != output_size:
                feature = resize(
                    feature,
                    size=output_size,
                    mode='bilinear',
                    align_corners=self.align_corners,
                )
            projected.append(feature)
        return self.context(torch.cat(projected, dim=1))

    def forward(self, inputs):
        return self.cls_seg(self.forward_features(inputs))
