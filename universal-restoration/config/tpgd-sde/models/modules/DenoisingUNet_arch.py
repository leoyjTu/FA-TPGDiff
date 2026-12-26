
import functools

import torch
from torch import nn
from torch.nn import functional as F

from .module_util import (
    SinusoidalPosEmb, NonLinearity, Upsample, Downsample,
    default_conv, ResBlock, LinearAttention, PreNorm, Residual,
)
from .attention import SpatialTransformer


# Dynamic Structure Relation Modulation (DSRM) weights differences across eight neighbors
class DynamicStructureRelationModulation(nn.Module):
    def __init__(self, feature_channels: int, struct_dim: int,
                 time_emb_dim: int, relation_dim: int = 32):
        super().__init__()
        self.directions = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        )
        self.current_projection = nn.Sequential(
            nn.Conv2d(feature_channels, relation_dim, 1),
            nn.GELU(),
        )
        self.structure_projection = nn.Sequential(
            nn.Conv2d(struct_dim, relation_dim, 1),
            nn.GELU(),
        )
        self.time_projection = nn.Linear(time_emb_dim, relation_dim)

        self.relation_fusion = nn.Sequential(
            nn.Conv2d(relation_dim * 2, relation_dim, 1),
            nn.GELU(),
            nn.Conv2d(relation_dim, len(self.directions), 1),
        )
        self.similarity_scale = nn.Parameter(torch.tensor(1.0))
        self.value_projection = nn.Conv2d(
            feature_channels, feature_channels, 1
        )
        self.output_projection = nn.Conv2d(
            feature_channels, feature_channels, 1
        )
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    @staticmethod
    def shift_feature(feature, dy, dx):
        h, w = feature.shape[-2:]
        padded = F.pad(feature, (1, 1, 1, 1), mode="replicate")
        return padded[
            :, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w
        ]

    def forward(self, feature, structure_map, time_emb):
        structure = F.interpolate(
            structure_map,
            size=feature.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        current = self.current_projection(feature)
        structure = self.structure_projection(structure)
        time_feature = self.time_projection(time_emb)[:, :, None, None]

        relation_feature = F.normalize(
            current.float(), dim=1, eps=1e-6
        )
        similarities = []
        for dy, dx in self.directions:
            neighbor = self.shift_feature(relation_feature, dy, dx)
            similarity = (relation_feature * neighbor).sum(
                dim=1, keepdim=True
            )
            similarities.append(similarity)
        similarities = torch.cat(similarities, dim=1)

        condition = torch.cat(
            [current, structure + time_feature], dim=1
        )
        logits = self.relation_fusion(condition)
        logits = logits.float() + self.similarity_scale.float() * similarities
        weights = torch.softmax(logits, dim=1)

        value = self.value_projection(feature)
        aggregated = torch.zeros_like(value)
        for index, (dy, dx) in enumerate(self.directions):
            neighbor = self.shift_feature(value, dy, dx)
            weight = weights[:, index:index + 1].to(value.dtype)
            aggregated = aggregated + weight * (neighbor - value)

        return feature + self.output_projection(aggregated)


# The local DAM branch gates spatially varying scales and shifts
class TimeSpatialResBlock(ResBlock):
    def __init__(self, *args, spatial_channels=21,
                 spatial_hidden=32, **kwargs):
        super().__init__(*args, **kwargs)

        self.state_projection = nn.Sequential(
            nn.Conv2d(kwargs["dim_in"], spatial_hidden, 1),
            nn.SiLU(),
        )

        self.spatial_projection = nn.Sequential(
            nn.Conv2d(spatial_channels, spatial_hidden, 1, bias=False),
            nn.SiLU(),
        )
        self.time_projection = nn.Linear(
            kwargs["time_emb_dim"], spatial_hidden
        )

        self.state_time_gate = nn.Sequential(
            nn.Conv2d(spatial_hidden, spatial_hidden, 1),
            nn.Sigmoid(),
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(spatial_hidden * 3, spatial_hidden, 1),
            nn.SiLU(),
            nn.Conv2d(spatial_hidden, 1, 1),
            nn.Sigmoid(),
        )

        self.spatial_affine = nn.Conv2d(
            spatial_hidden, kwargs["dim_out"] * 2, 1, bias=False
        )
        nn.init.zeros_(self.spatial_affine.weight)

    def forward(self, x, time_emb, deg_spatial_map):
        global_scale, global_shift = self.mlp(
            time_emb
        )[:, :, None, None].chunk(2, dim=1)

        degradation = F.interpolate(
            deg_spatial_map,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        degradation = self.spatial_projection(degradation)
        state = self.state_projection(x)
        time_condition = self.time_projection(time_emb)[:, :, None, None]

        state_gate = self.state_time_gate(state + time_condition)
        local_condition = degradation * state_gate

        gate_input = torch.cat(
            [degradation, state, state * degradation + time_condition],
            dim=1,
        )
        spatial_gate = self.spatial_gate(gate_input)

        local_scale, local_shift = self.spatial_affine(
            local_condition
        ).chunk(2, dim=1)
        local_scale = local_scale * spatial_gate
        local_shift = local_shift * spatial_gate

        h = self.block1(
            x,
            scale_shift=(
                global_scale + local_scale,
                global_shift + local_shift,
            ),
        )
        h = self.block2(h)
        return h + self.res_conv(x)


class ConditionalUNet(nn.Module):
    def __init__(self, in_nc, out_nc, nf, ch_mult=(1, 2, 4, 4),
                 context_dim=512, struct_context_dim=256,
                 struct_spatial_size=16):
        super().__init__()
        self.depth = len(ch_mult)
        num_head_channels = 32
        dim_head = num_head_channels

        block_class = functools.partial(
            ResBlock, conv=default_conv, act=NonLinearity()
        )
        spatial_block_class = functools.partial(
            TimeSpatialResBlock, conv=default_conv,
            act=NonLinearity()
        )

        self.init_conv = default_conv(in_nc * 2, nf, 7)
        time_dim = nf * 4
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(nf),
            nn.Linear(nf, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        self.prompt = nn.Parameter(torch.rand(1, time_dim))
        self.text_mlp = nn.Sequential(
            nn.Linear(context_dim, time_dim),
            NonLinearity(),
            nn.Linear(time_dim, time_dim),
        )
        self.prompt_mlp = nn.Linear(time_dim, time_dim)

        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.structure_modulations_down = nn.ModuleList()
        self.structure_modulations_up = nn.ModuleList()
        channels = [1, *ch_mult]

        for i in range(self.depth):
            dim_in = nf * channels[i]
            dim_out = nf * channels[i + 1]
            heads_in = dim_in // num_head_channels
            heads_out = dim_out // num_head_channels

            att_down = (
                LinearAttention(dim_in) if i < 3 else
                SpatialTransformer(
                    dim_in, heads_in, dim_head,
                    depth=1, context_dim=context_dim
                )
            )
            att_up = (
                LinearAttention(dim_out) if i < 3 else
                SpatialTransformer(
                    dim_out, heads_out, dim_head,
                    depth=1, context_dim=context_dim
                )
            )

            self.downs.append(nn.ModuleList([
                block_class(
                    dim_in=dim_in, dim_out=dim_in,
                    time_emb_dim=time_dim
                ),
                block_class(
                    dim_in=dim_in, dim_out=dim_in,
                    time_emb_dim=time_dim
                ),
                Residual(PreNorm(dim_in, att_down)),
                Downsample(dim_in, dim_out)
                if i != self.depth - 1
                else default_conv(dim_in, dim_out),
            ]))

            if i < self.depth - 1:
                self.structure_modulations_down.append(
                    DynamicStructureRelationModulation(
                        feature_channels=dim_in,
                        struct_dim=struct_context_dim,
                        time_emb_dim=time_dim,
                    )
                )

            up_stage = self.depth - 1 - i
            first_up_block = (
                spatial_block_class if up_stage in (1, 2)
                else block_class
            )

            self.ups.insert(0, nn.ModuleList([
                first_up_block(
                    dim_in=dim_out + dim_in,
                    dim_out=dim_out,
                    time_emb_dim=time_dim,
                ),
                block_class(
                    dim_in=dim_out + dim_in,
                    dim_out=dim_out,
                    time_emb_dim=time_dim,
                ),
                Residual(PreNorm(dim_out, att_up)),
                Upsample(dim_out, dim_in) if i != 0
                else default_conv(dim_out, dim_in),
            ]))

            if i < self.depth - 1:
                self.structure_modulations_up.insert(
                    0,
                    DynamicStructureRelationModulation(
                        feature_channels=dim_out,
                        struct_dim=struct_context_dim,
                        time_emb_dim=time_dim,
                    ),
                )

        mid_dim = nf * channels[-1]
        num_heads_mid = mid_dim // num_head_channels

        self.mid_block1 = block_class(
            dim_in=mid_dim, dim_out=mid_dim,
            time_emb_dim=time_dim
        )
        self.mid_attn = Residual(PreNorm(
            mid_dim,
            SpatialTransformer(
                mid_dim, num_heads_mid, dim_head,
                depth=1, context_dim=context_dim
            )
        ))
        self.mid_block2 = block_class(
            dim_in=mid_dim, dim_out=mid_dim,
            time_emb_dim=time_dim
        )
        self.final_res_block = block_class(
            dim_in=nf * 2, dim_out=nf,
            time_emb_dim=time_dim
        )
        self.final_conv = nn.Conv2d(nf, out_nc, 3, 1, 1)

    def check_image_size(self, x, h, w):
        stride = 2 ** self.depth
        pad_h = (stride - h % stride) % stride
        pad_w = (stride - w % stride) % stride
        return F.pad(x, (0, pad_w, 0, pad_h), "reflect")

    def forward(self, xt, cond, time, deg_context,
                semantic_context, structure_map, deg_spatial_map):
        if isinstance(time, (int, float)):
            time = torch.tensor([time], device=xt.device)

        x = torch.cat([xt - cond, cond], dim=1)
        height, width = x.shape[-2:]
        x = self.check_image_size(x, height, width)
        x = self.init_conv(x)
        initial = x

        t = self.time_mlp(time)
        # Degradation-Adaptive Modulation (DAM) adds a degradation-dependent prompt to the time embedding
        prompt_embedding = torch.softmax(
            self.text_mlp(deg_context), dim=1
        ) * self.prompt
        t = t + self.prompt_mlp(prompt_embedding)

        skip_features = []
        for index, (block1, block2, attn, downsample) in enumerate(
            self.downs
        ):
            x = block1(x, t)
            if index < self.depth - 1:
                x = self.structure_modulations_down[index](
                    x, structure_map, t
                )
            skip_features.append(x)
            x = block2(x, t)
            x = attn(x, context=semantic_context)
            skip_features.append(x)
            x = downsample(x)

        x = self.mid_block1(x, t)
        x = self.mid_attn(x, context=semantic_context)
        x = self.mid_block2(x, t)

        for index, (block1, block2, attn, upsample) in enumerate(
            self.ups
        ):
            x = torch.cat([x, skip_features.pop()], dim=1)
            x = (
                block1(x, t, deg_spatial_map)
                if index in (1, 2)
                else block1(x, t)
            )
            if index >= 1:
                x = self.structure_modulations_up[index - 1](
                    x, structure_map, t
                )
            x = torch.cat([x, skip_features.pop()], dim=1)
            x = block2(x, t)
            x = attn(x, context=semantic_context)
            x = upsample(x)

        x = torch.cat([x, initial], dim=1)
        x = self.final_res_block(x, t)
        x = self.final_conv(x)
        return x[..., :height, :width].contiguous()
