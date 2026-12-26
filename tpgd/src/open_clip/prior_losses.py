import math

import torch
from torch import nn
from torch.nn import functional as F


# ------------------------------ Semantic prior ------------------------------

class SemanticPriorLoss(nn.Module):
    """Align global semantics, difficult patches, and patch relationships."""

    def __init__(self, lambda_global=1.0, lambda_local=1.0,
                 lambda_relation=0.1, tau_local=0.1):
        super().__init__()
        if tau_local <= 0:
            raise ValueError("tau_local must be positive")
        self.lambda_global = float(lambda_global)
        self.lambda_local = float(lambda_local)
        self.lambda_relation = float(lambda_relation)
        self.tau_local = float(tau_local)

    def forward(self, student_global, teacher_global, student_patch, teacher_patch):
        with torch.autocast(device_type=student_global.device.type, enabled=False):
            student_global = student_global.float()
            teacher_global = teacher_global.detach().float()
            student_patch = student_patch.float()
            teacher_patch = teacher_patch.detach().float()

            loss_global = (
                1 - F.cosine_similarity(student_global, teacher_global, dim=-1, eps=1e-6)
            ).mean()

            patch_distance = 1 - F.cosine_similarity(
                student_patch, teacher_patch, dim=-1, eps=1e-6
            )
            local_weight = torch.softmax(
                patch_distance / self.tau_local, dim=1
            ).detach()
            loss_local = (local_weight * patch_distance).sum(dim=1).mean()

            relation_teacher = teacher_patch @ teacher_patch.transpose(-1, -2)
            relation_student = student_patch @ student_patch.transpose(-1, -2)
            loss_relation = F.l1_loss(relation_student, relation_teacher)

            loss_total = (
                self.lambda_global * loss_global
                + self.lambda_local * loss_local
                + self.lambda_relation * loss_relation
            )

        return {
            "loss_sem_global": loss_global,
            "loss_sem_local": loss_local,
            "loss_sem_relation": loss_relation,
            "loss_sem_total": loss_total,
        }


# ----------------------------- Structural prior -----------------------------

def structure_valid_mask(source_valid, target_size):
    valid = (source_valid.float() >= 0.5).float()
    coverage = F.adaptive_avg_pool2d(valid, target_size)
    return (coverage >= 1 - 1e-6).to(valid.dtype)


def relation_mask(spatial_valid, relation):
    height, width = spatial_valid.shape[-2:]
    boundary = relation.validity_mask(
        height, width, spatial_valid.device, spatial_valid.dtype
    )
    masks = []
    index = 0
    for dilation in relation.dilations:
        for base_dy, base_dx in relation.direction_order:
            dy, dx = base_dy * dilation, base_dx * dilation
            neighbor_valid = torch.roll(
                spatial_valid, shifts=(-dy, -dx), dims=(-2, -1)
            )
            masks.append(
                spatial_valid * neighbor_valid * boundary[:, index:index + 1]
            )
            index += 1
    return torch.cat(masks, dim=1)


def apply_structure_transform(x, transform_index):
    if transform_index == 0:
        return torch.flip(x, dims=(-1,))
    if transform_index == 1:
        return torch.flip(x, dims=(-2,))
    return torch.rot90(x, transform_index - 1, dims=(-2, -1))


class StructurePriorLoss(nn.Module):
    """Preserve local relations, discriminate positions, and enforce equivariance."""

    def __init__(self, lambda_relation=1.0, lambda_contrast=0.1,
                 lambda_equiv=0.5, tau_contrast=0.1):
        super().__init__()
        if tau_contrast <= 0:
            raise ValueError("Structure contrast temperature must be positive")
        self.lambda_relation = float(lambda_relation)
        self.lambda_contrast = float(lambda_contrast)
        self.lambda_equiv = float(lambda_equiv)
        self.tau_contrast = float(tau_contrast)

    @staticmethod
    def _masked_smooth_l1(prediction, target, spatial_valid):
        mask = spatial_valid.to(dtype=prediction.dtype).expand_as(prediction)
        error = F.smooth_l1_loss(prediction, target, reduction="none")
        return (error * mask).sum() / mask.sum().clamp_min(1.0)

    @staticmethod
    def _masked_cosine_consistency(prediction, target, spatial_valid):
        prediction = F.normalize(prediction, dim=1, eps=1e-6)
        target = F.normalize(target, dim=1, eps=1e-6)
        error = 1 - (prediction * target).sum(dim=1, keepdim=True)
        mask = spatial_valid.to(dtype=error.dtype)
        return (error * mask).sum() / mask.sum().clamp_min(1.0)

    @staticmethod
    def _symmetric_position_contrast(logits, pair_valid):
        def direction_loss(scores, valid):
            scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
            positive = torch.diagonal(scores, dim1=-2, dim2=-1)
            row_valid = (valid.sum(dim=-1) >= 2) & torch.diagonal(
                valid, dim1=-2, dim2=-1
            )
            row_loss = torch.logsumexp(scores, dim=-1) - positive
            row_weight = row_valid.to(row_loss.dtype)
            count = row_weight.sum(dim=-1)
            sample_loss = (row_loss * row_weight).sum(dim=-1) / count.clamp_min(1)
            sample_valid = (count > 0).to(row_loss.dtype)
            return (sample_loss * sample_valid).sum() / sample_valid.sum().clamp_min(1)

        return 0.5 * (
            direction_loss(logits, pair_valid)
            + direction_loss(logits.transpose(1, 2), pair_valid.transpose(1, 2))
        )

    def _position_contrast(self, map_gt, map_lq, token_valid):
        feature_gt = F.normalize(map_gt, dim=-1, eps=1e-6)
        feature_lq = F.normalize(map_lq, dim=-1, eps=1e-6)
        similarity = feature_lq @ feature_gt.transpose(1, 2)
        token_valid = token_valid.bool()
        pair_valid = token_valid[:, :, None] & token_valid[:, None, :]
        return self._symmetric_position_contrast(
            similarity / self.tau_contrast, pair_valid
        )

    def _equivariance_loss(
        self, raw_gt, raw_lq, map_gt, map_lq, source_valid, spatial_valid,
        transform_index, encoder, relation, fusion, encode_pair,
    ):
        transformed_gt = apply_structure_transform(raw_gt, transform_index)
        transformed_lq = apply_structure_transform(raw_lq, transform_index)
        transformed_valid = apply_structure_transform(source_valid, transform_index)

        output_gt, output_lq = encode_pair(
            encoder, relation, fusion, transformed_gt, transformed_lq
        )
        output_gt = output_gt["map"].float()
        output_lq = output_lq["map"].float()
        target_gt = apply_structure_transform(map_gt, transform_index)
        target_lq = apply_structure_transform(map_lq, transform_index)

        forward_valid = structure_valid_mask(transformed_valid, output_gt.shape[-2:])
        target_valid = apply_structure_transform(spatial_valid, transform_index)
        equiv_valid = forward_valid * target_valid

        loss_cos = 0.5 * (
            self._masked_cosine_consistency(output_gt, target_gt, equiv_valid)
            + self._masked_cosine_consistency(output_lq, target_lq, equiv_valid)
        )
        loss_smooth = 0.5 * (
            self._masked_smooth_l1(output_gt, target_gt, equiv_valid)
            + self._masked_smooth_l1(output_lq, target_lq, equiv_valid)
        )
        return loss_cos + 0.1 * loss_smooth, loss_cos, loss_smooth

    def forward(
        self, raw_gt, raw_lq, structure_gt, structure_lq, source_valid,
        encoder, relation, fusion, encode_pair, full_equivariance=True,
    ):
        spatial_valid = structure_valid_mask(
            source_valid, structure_gt["map"].shape[-2:]
        )
        relation_gt = structure_gt["relation"].float()
        relation_lq = structure_lq["relation"].float()
        relation_valid = relation_mask(spatial_valid, relation)
        loss_relation = (
            (relation_lq - relation_gt).abs() * relation_valid
        ).sum() / relation_valid.sum().clamp_min(1.0)

        map_gt = structure_gt["map"].float()
        map_lq = structure_lq["map"].float()
        loss_contrast = self._position_contrast(
            map_gt.flatten(2).transpose(1, 2),
            map_lq.flatten(2).transpose(1, 2),
            spatial_valid.flatten(1),
        )

        if self.training:
            transform_indices = (int(torch.randint(0, 5, ())),)
        elif full_equivariance:
            transform_indices = range(5)
        else:
            transform_indices = (0,)

        equivariance = [
            self._equivariance_loss(
                raw_gt, raw_lq, map_gt, map_lq, source_valid, spatial_valid,
                index, encoder, relation, fusion, encode_pair,
            )
            for index in transform_indices
        ]
        loss_equiv, loss_equiv_cos, loss_equiv_smooth = (
            torch.stack(terms).mean() for terms in zip(*equivariance)
        )
        loss_total = (
            self.lambda_relation * loss_relation
            + self.lambda_contrast * loss_contrast
            + self.lambda_equiv * loss_equiv
        )
        return {
            "loss_struct_relation": loss_relation,
            "loss_struct_contrast": loss_contrast,
            "loss_struct_equiv": loss_equiv,
            "loss_struct_equiv_cos": loss_equiv_cos,
            "loss_struct_equiv_smooth": loss_equiv_smooth,
            "loss_struct_total": loss_total,
        }

    def config(self, encoder, relation, total_weight):
        spatial_size = encoder.spatial_size
        return {
            "feature_dim": encoder.feature_dim,
            "spatial_size": spatial_size,
            "token_count": spatial_size * spatial_size,
            "relation_dim": relation.relation_dim,
            "dilations": list(relation.dilations),
            "direction_order": [list(offset) for offset in relation.direction_order],
            "w_struct": total_weight,
            "lambda_struct_relation": self.lambda_relation,
            "lambda_struct_contrast": self.lambda_contrast,
            "lambda_struct_equiv": self.lambda_equiv,
            "tau_struct_contrast": self.tau_contrast,
        }


# ----------------------------- Degradation prior ----------------------------

class LocalEffectLoss(nn.Module):
    """Supervise MDEL response (d), mean shift (m), and residual (r)."""

    def __init__(self, lambda_corr=0.1, lambda_grad=0.1, alpha_r=1.0,
                 pearson_eps=1e-6):
        super().__init__()
        if not math.isfinite(float(pearson_eps)) or pearson_eps <= 0:
            raise ValueError("MDEL Pearson epsilon must be finite and positive")
        self.lambda_corr = float(lambda_corr)
        self.lambda_grad = float(lambda_grad)
        self.alpha_r = float(alpha_r)
        self.pearson_eps = float(pearson_eps)

    def config(self):
        return {
            "lambda_corr": self.lambda_corr,
            "lambda_grad": self.lambda_grad,
            "alpha_r": self.alpha_r,
            "pearson_eps": self.pearson_eps,
            "smooth_l1_beta": 1.0,
        }

    def _weighted_residual_loss(self, truth, valid_mask, error):
        weight = 1 + self.alpha_r * truth.abs()
        weighted_mask = valid_mask * weight
        return (weighted_mask * error).sum() / weighted_mask.sum().clamp_min(1)

    def _spatial_pearson_loss(self, prediction, truth, valid_mask):
        mask = valid_mask.expand_as(prediction)
        count = mask.sum((-2, -1)).clamp_min(1)
        prediction_mean = (prediction * mask).sum((-2, -1)) / count
        truth_mean = (truth * mask).sum((-2, -1)) / count
        prediction_centered = (prediction - prediction_mean[..., None, None]) * mask
        truth_centered = (truth - truth_mean[..., None, None]) * mask
        covariance = (prediction_centered * truth_centered).sum((-2, -1)) / count
        prediction_variance = prediction_centered.square().sum((-2, -1)) / count
        truth_variance = truth_centered.square().sum((-2, -1)) / count
        denominator = (
            (prediction_variance + self.pearson_eps)
            * (truth_variance + self.pearson_eps)
        ).sqrt()
        correlation = (covariance / denominator).clamp(-1, 1)
        eligible = (
            (mask.sum((-2, -1)) > 1) & (truth_variance > self.pearson_eps)
        ).to(prediction.dtype)
        return ((1 - correlation) * eligible).sum() / eligible.sum().clamp_min(1)

    @staticmethod
    def _spatial_gradient_loss(prediction, truth, valid_mask):
        loss_sum = prediction.new_zeros(())
        pair_count = prediction.new_zeros(())
        channels = prediction.shape[1]
        for dimension in (-1, -2):
            if dimension == -1:
                prediction_gradient = prediction[..., 1:] - prediction[..., :-1]
                truth_gradient = truth[..., 1:] - truth[..., :-1]
                pair_mask = valid_mask[..., 1:] * valid_mask[..., :-1]
            else:
                prediction_gradient = prediction[..., 1:, :] - prediction[..., :-1, :]
                truth_gradient = truth[..., 1:, :] - truth[..., :-1, :]
                pair_mask = valid_mask[..., 1:, :] * valid_mask[..., :-1, :]
            error = F.smooth_l1_loss(
                prediction_gradient, truth_gradient, reduction="none"
            )
            loss_sum = loss_sum + (pair_mask * error).sum()
            pair_count = pair_count + channels * pair_mask.sum()
        return loss_sum / pair_count.clamp_min(1)

    def forward(self, prediction, target):
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction = prediction.float()
            truth = target["description"].float()
            valid_mask = target["valid_mask"].float()
            fit_weight = target["fit_weight"].float()
            denominator = valid_mask.sum().clamp_min(1)

            error = F.smooth_l1_loss(prediction, truth, reduction="none")
            error_d, error_m, error_r = error[:, :9], error[:, 9:12], error[:, 12:]
            prediction_r, truth_r = prediction[:, 12:], truth[:, 12:]

            loss_d = (valid_mask * fit_weight * error_d).sum() / (9 * denominator)
            loss_m = (valid_mask * error_m).sum() / (3 * denominator)
            loss_r = (
                self._weighted_residual_loss(truth_r, valid_mask, error_r)
                + self.lambda_corr * self._spatial_pearson_loss(
                    prediction_r, truth_r, valid_mask
                )
                + self.lambda_grad * self._spatial_gradient_loss(
                    prediction_r, truth_r, valid_mask
                )
            )
            return {
                "loss": loss_d + loss_m + loss_r,
                "L_d": loss_d,
                "L_m": loss_m,
                "L_r": loss_r,
            }
