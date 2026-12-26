import math
from typing import Any, Dict

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .prior_losses import LocalEffectLoss, SemanticPriorLoss, StructurePriorLoss


STRUCTURE_DIRECTIONS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)

# MDEL target specification. Kept as metadata for callers that record it.
TARGET_DEFINITION = {
    "color_space": "RGB [0,1]",
    "luminance": [.299, .587, .114],
    "haar_low": [1 / math.sqrt(2), 1 / math.sqrt(2)],
    "haar_high": [1 / math.sqrt(2), -1 / math.sqrt(2)],
    "haar_dilations": [1, 2],
    "haar_recursive": True,
    "haar_stride": 1,
    "haar_phase": "forward correlation; first letter vertical",
    "band_order": ["LH", "HL", "HH"],
    "padding": "reflect; common invalid support radius 10",
    "grid": "origin (0,0), step (4,4)",
    "response": "1-(C_XY+lambda)/(V_X+lambda)",
    "mean": "(mu_Y-mu_X)/s_m, low RGB only",
    "residual": "log1p(max(V_Y+a*a*V_X-2*a*C_XY,0)/s_v2)",
    "smooth_l1_beta": 1.0,
}


# --------------------------- Structural prior ---------------------------

class StructureResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x + self.block(x))


class StructureDownStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 2):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
        )
        self.residual = StructureResidualBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual(self.down(x))


class StructureEncoder(nn.Module):
    def __init__(self, feature_dim: int = 256, spatial_size: int = 16):
        super().__init__()
        self.feature_dim = feature_dim
        self.spatial_size = spatial_size
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            StructureResidualBlock(32),
        )
        self.stages = nn.Sequential(
            StructureDownStage(32, 64),
            StructureDownStage(64, 96),
            StructureDownStage(96, 160),
            StructureDownStage(160, feature_dim, stride=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feature = self.stages(self.stem(image))
        if feature.shape[-2:] != (self.spatial_size, self.spatial_size):
            feature = F.adaptive_avg_pool2d(
                feature, (self.spatial_size, self.spatial_size)
            )
        return feature


class NeighborhoodRelation(nn.Module):
    """Cosine similarity to eight neighbors at each specified dilation."""

    def __init__(self, dilations=(1, 2)):
        super().__init__()
        self.dilations = tuple(int(d) for d in dilations)
        self.direction_order = STRUCTURE_DIRECTIONS
        self.offsets = tuple(
            (dy * dilation, dx * dilation)
            for dilation in self.dilations
            for dy, dx in self.direction_order
        )
        self.relation_dim = len(self.offsets)

    def validity_mask(self, height: int, width: int, device, dtype=torch.float32):
        yy = torch.arange(height, device=device)[:, None]
        xx = torch.arange(width, device=device)[None, :]
        masks = []
        for dy, dx in self.offsets:
            valid = (
                (yy + dy >= 0) & (yy + dy < height)
                & (xx + dx >= 0) & (xx + dx < width)
            )
            masks.append(valid.to(dtype=dtype)[None, None])
        return torch.cat(masks, dim=1)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(feature.float(), dim=1, eps=1e-6)
        height, width = normalized.shape[-2:]
        validity = self.validity_mask(
            height, width, normalized.device, normalized.dtype
        )
        relations = []
        for index, (dy, dx) in enumerate(self.offsets):
            neighbor = torch.roll(normalized, shifts=(-dy, -dx), dims=(-2, -1))
            similarity = (normalized * neighbor).sum(dim=1, keepdim=True)
            relations.append(similarity * validity[:, index:index + 1])
        return torch.cat(relations, dim=1)


def encode_structure(encoder, relation, fusion, image):
    feature = encoder(image)
    relation_map = relation(feature)
    structure_map = fusion(torch.cat(
        [feature, relation_map.to(dtype=feature.dtype)], dim=1
    ))
    return {
        "feature": feature,
        "relation": relation_map,
        "map": structure_map,
        "tokens": structure_map.flatten(2).transpose(1, 2).contiguous(),
    }


def encode_structure_pair(encoder, relation, fusion, first, second):
    batch_size = first.shape[0]
    encoded = encode_structure(
        encoder, relation, fusion, torch.cat([first, second], dim=0)
    )
    return (
        {name: value[:batch_size] for name, value in encoded.items()},
        {name: value[batch_size:] for name, value in encoded.items()},
    )


# ---------------------------- Semantic prior ----------------------------

def encode_semantic(encoder: nn.Module, image: torch.Tensor):
    """Return normalized global and patch features from the project's CLIP encoder."""
    global_feature, patch_feature = encoder(image)[:2]
    # The project encoder returns unprojected patch features when dimensions differ.
    if patch_feature.shape[-1] != global_feature.shape[-1]:
        patch_feature = encoder.ln_post(patch_feature) @ encoder.proj
    return (
        F.normalize(global_feature.float(), dim=-1, eps=1e-6),
        F.normalize(patch_feature.float(), dim=-1, eps=1e-6),
    )


# --------------------------- Degradation prior ---------------------------

def _gaussian(size: int, sigma: float) -> torch.Tensor:
    coordinates = torch.arange(size, dtype=torch.float64) - size // 2
    kernel = torch.exp(-coordinates.square() / (2 * sigma ** 2))
    kernel /= kernel.sum()
    return (kernel[:, None] * kernel[None, :])[None, None].float()


class LocalEffectTargetBuilder(nn.Module):
    """Build 21-channel MDEL targets from paired RGB GT/LQ images."""

    def __init__(self, low_size=7, low_sigma=1.2, window_size=15,
                 window_sigma=3.0, stride=4, lambda_ratio=1e-3,
                 tau_ratio=1e-2, variance_floor=1e-6):
        super().__init__()
        self.config = {
            "low_size": low_size,
            "low_sigma": low_sigma,
            "window_size": window_size,
            "window_sigma": window_sigma,
            "stride": stride,
            "lambda_ratio": lambda_ratio,
            "tau_ratio": tau_ratio,
            "variance_floor": variance_floor,
        }
        self.register_buffer("low_kernel", _gaussian(low_size, low_sigma))
        self.register_buffer("window", _gaussian(window_size, window_sigma))

        low = torch.tensor([1., 1.]) / math.sqrt(2)
        high = torch.tensor([1., -1.]) / math.sqrt(2)
        self.register_buffer("haar", torch.stack([
            torch.outer(low, low),
            torch.outer(low, high),
            torch.outer(high, low),
            torch.outer(high, high),
        ])[:, None])

        self.register_buffer("lambdas", torch.full((9,), variance_floor * lambda_ratio))
        self.register_buffer("taus", torch.full((9,), variance_floor * tau_ratio))
        self.register_buffer("s_m", torch.ones(3))
        self.register_buffer("s_v2", torch.ones(9))
        self.register_buffer("calibrated", torch.tensor(False))

    def validate_statistics(self):
        statistics = {
            "lambda": self.lambdas,
            "tau": self.taus,
            "s_m": self.s_m,
            "s_v2": self.s_v2,
        }
        invalid = [
            name for name, value in statistics.items()
            if not bool(torch.isfinite(value).all()) or not bool((value > 0).all())
        ]
        if invalid:
            raise FloatingPointError(
                "Non-finite or non-positive MDEL statistics: " + ", ".join(invalid)
            )

    @staticmethod
    def _filter(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        radius = kernel.shape[-1] // 2
        padded = F.pad(x, (radius,) * 4, mode="reflect")
        weights = kernel.expand(x.shape[1], 1, -1, -1)
        return F.conv2d(padded, weights, groups=x.shape[1])

    def analyze(self, image: torch.Tensor) -> torch.Tensor:
        low = self._filter(image, self.low_kernel)
        luminance = (
            image[:, :1] * .299 + image[:, 1:2] * .587 + image[:, 2:3] * .114
        )
        scale1 = F.conv2d(
            F.pad(luminance, (0, 1, 0, 1), mode="reflect"), self.haar
        )
        scale2 = F.conv2d(
            F.pad(scale1[:, :1], (0, 2, 0, 2), mode="reflect"),
            self.haar, dilation=2,
        )
        return torch.cat([low, scale1[:, 1:], scale2[:, 1:]], dim=1)

    def _moments(self, x: torch.Tensor, y: torch.Tensor):
        center_x = x.mean((-2, -1), keepdim=True)
        center_y = y.mean((-2, -1), keepdim=True)
        centered_x, centered_y = x - center_x, y - center_y
        expectation_x = self._filter(centered_x, self.window)
        expectation_y = self._filter(centered_y, self.window)
        variance_x = (
            self._filter(centered_x.square(), self.window) - expectation_x.square()
        ).clamp_min(0)
        variance_y = (
            self._filter(centered_y.square(), self.window) - expectation_y.square()
        ).clamp_min(0)
        covariance = (
            self._filter(centered_x * centered_y, self.window)
            - expectation_x * expectation_y
        )
        return (
            expectation_x + center_x,
            expectation_y + center_y,
            variance_x,
            variance_y,
            covariance,
        )

    @staticmethod
    def _valid(image: torch.Tensor, source_valid: torch.Tensor | None):
        if source_valid is None:
            source_valid = torch.ones_like(image[:, :1])
        invalid = (source_valid.to(image) < .5).to(image.dtype)
        invalid = F.pad(invalid, (10,) * 4, value=1)
        return 1 - F.max_pool2d(invalid, 21, stride=1)

    def _compute(self, hq, lq, source_valid=None):
        mean_x, mean_y, variance_x, variance_y, covariance = self._moments(
            self.analyze(hq), self.analyze(lq)
        )
        regularizer = self.lambdas[None, :, None, None]
        threshold = self.taus[None, :, None, None]

        response = (covariance + regularizer) / (variance_x + regularizer)
        residual_variance = (
            variance_y + response.square() * variance_x - 2 * response * covariance
        ).clamp_min(0)
        mean_shift = (mean_y - mean_x)[:, :3]

        # d: response change (9), m: low-frequency RGB shift (3),
        # r: residual variation (9).
        d = 1 - response
        m = mean_shift / self.s_m[None, :, None, None]
        r = torch.log1p(residual_variance / self.s_v2[None, :, None, None])
        description = torch.cat([d, m, r], dim=1)

        step = self.config["stride"]
        grid = (slice(None), slice(None), slice(None, None, step),
                slice(None, None, step))
        return {
            "description": description[grid],
            "fit_weight": (variance_x / (variance_x + threshold))[grid],
            "valid_mask": self._valid(hq, source_valid)[grid],
            "variance_x": variance_x[grid],
            "raw_m": mean_shift[grid],
            "raw_v": residual_variance[grid],
        }

    @torch.no_grad()
    def forward(self, hq, lq, source_valid=None):
        with torch.autocast(device_type=hq.device.type, enabled=False):
            with torch.backends.cudnn.flags(
                enabled=torch.backends.cudnn.enabled,
                benchmark=torch.backends.cudnn.benchmark,
                deterministic=torch.backends.cudnn.deterministic,
                allow_tf32=False,
            ):
                return self._compute(hq.float(), lq.float(), source_valid)

    @staticmethod
    def _reduce_calibration_statistics(packed, distributed):
        if distributed:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "Distributed MDEL calibration requires an initialized process group"
                )
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        return packed

    @torch.no_grad()
    def calibrate(self, loader, device, max_batches=None, distributed=False,
                  progress_callback=None):
        if bool(self.calibrated):
            raise RuntimeError(
                "Statistics already calibrated; never re-estimate on validation/test"
            )

        total_batches = len(loader)
        floor = self.config["variance_floor"]

        # Pass 1: estimate channel-wise GT variance and derive lambda/tau.
        variance_sum = torch.zeros(9, device=device, dtype=torch.float64)
        count = torch.zeros((), device=device, dtype=torch.float64)
        for index, batch in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            target = self(
                batch["GT"].to(device), batch["LQ"].to(device),
                batch["source_valid"].to(device),
            )
            mask = target["valid_mask"].double()
            variance_sum += (target["variance_x"].double() * mask).sum((0, 2, 3))
            count += mask.sum()
            if progress_callback is not None:
                progress_callback(1, index + 1, total_batches)

        packed = self._reduce_calibration_statistics(
            torch.cat([variance_sum, count.reshape(1)]), distributed
        )
        variance_sum, count = packed[:9], packed[9]
        if count.item() == 0:
            raise ValueError("Calibration has no valid pixels")

        variance_scale = (variance_sum / count).clamp_min(floor)
        self.lambdas.copy_(variance_scale * self.config["lambda_ratio"])
        self.taus.copy_(variance_scale * self.config["tau_ratio"])

        # Pass 2: use the global lambda/tau to estimate m/r normalization scales.
        mean_squares = torch.zeros(3, device=device, dtype=torch.float64)
        residual_sum = torch.zeros(9, device=device, dtype=torch.float64)
        count = torch.zeros((), device=device, dtype=torch.float64)
        for index, batch in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            target = self(
                batch["GT"].to(device), batch["LQ"].to(device),
                batch["source_valid"].to(device),
            )
            mask = target["valid_mask"].double()
            mean_squares += (target["raw_m"].double().square() * mask).sum((0, 2, 3))
            residual_sum += (target["raw_v"].double() * mask).sum((0, 2, 3))
            count += mask.sum()
            if progress_callback is not None:
                progress_callback(2, index + 1, total_batches)

        packed = self._reduce_calibration_statistics(
            torch.cat([mean_squares, residual_sum, count.reshape(1)]), distributed
        )
        mean_squares, residual_sum, count = packed[:3], packed[3:12], packed[12]
        if count.item() == 0:
            raise ValueError(
                "Second calibration pass has no valid pixels; use a re-iterable loader"
            )

        self.s_m.copy_((mean_squares / count).clamp_min(floor).sqrt())
        self.s_v2.copy_((residual_sum / count).clamp_min(floor))
        self.validate_statistics()
        self.calibrated.fill_(True)


class EffectResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


# LDEL refers to Multi-Frequency Degradation Effect Learning (MDEL) in the paper.
class LocalEffectEncoder(nn.Module):
    """Predict d(9), m(3), r(9) at one quarter input resolution."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1),
            nn.GELU(),
            EffectResidualBlock(24),
        )
        self.detail_down = nn.Sequential(
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GELU(),
            EffectResidualBlock(32),
        )
        self.down1 = self._down(32, 64)
        self.down2 = self._down(64, 96)
        self.context = self._down(96, 128)
        self.fuse = nn.Sequential(
            nn.Conv2d(256, 96, 1),
            EffectResidualBlock(96),
        )
        self.response_head = nn.Conv2d(96, 9, 1)
        self.mean_head = nn.Conv2d(96, 3, 1)
        self.residual_head = nn.Conv2d(96, 9, 1)

    @staticmethod
    def _down(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1),
            EffectResidualBlock(out_channels),
            EffectResidualBlock(out_channels),
        )

    def forward(self, lq):
        detail = self.detail_down(self.detail(lq))
        feature = self.down2(self.down1(self.stem(lq)))
        context = F.interpolate(
            self.context(feature), size=feature.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        fused = self.fuse(torch.cat([detail, feature, context], dim=1))
        d = self.response_head(fused)
        m = self.mean_head(fused)
        r = F.softplus(self.residual_head(fused))
        return torch.cat([d, m, r], dim=1)


# DAM uses both the spatial degradation map and its pooled projection.
class LocalEffectConditioner(nn.Module):
    def __init__(self, condition_dim, freeze_encoder=True):
        super().__init__()
        self.encoder = LocalEffectEncoder()
        self.projection = nn.Sequential(
            nn.Linear(21, 128), nn.GELU(), nn.Linear(128, condition_dim)
        )
        self.freeze_encoder = freeze_encoder
        self.encoder.requires_grad_(not freeze_encoder)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, lq):
        if self.freeze_encoder:
            with torch.no_grad():
                prediction = self.encoder(lq)
        else:
            prediction = self.encoder(lq)
        return {
            "context": self.projection(prediction.mean((-2, -1))),
            "prediction": prediction,
        }


# ------------------------------ Stage-I model ------------------------------

class PriorStageModel(nn.Module):
    def __init__(
        self,
        teacher_encoder: nn.Module,
        student_encoder: nn.Module,
        content_loss_weight: float = 1.0,
        deg_loss_weight: float = 1.0,
        target_config=None,
        lambda_global: float = 1.0,
        lambda_local: float = 1.0,
        lambda_relation: float = 0.1,
        tau_local: float = 0.1,
        structure_loss_weight: float = 1.0,
        lambda_struct_relation: float = 1.0,
        lambda_struct_contrast: float = 0.1,
        lambda_struct_equiv: float = 0.5,
        tau_struct_contrast: float = 0.1,
        structure_feature_dim: int = 256,
        structure_spatial_size: int = 16,
        structure_dilations=(1, 2),
        lambda_corr: float = 0.1,
        lambda_grad: float = 0.1,
        alpha_r: float = 1.0,
    ):
        super().__init__()
        self.teacher = teacher_encoder
        self.student = student_encoder
        for encoder in (self.teacher, self.student):
            encoder.output_tokens = True
        self.teacher.requires_grad_(False)
        self.teacher.eval()

        # Keep original module registration order for optimizer state loading.
        self.effect_encoder = LocalEffectEncoder()
        self.effect_builder = LocalEffectTargetBuilder(**(target_config or {}))
        self.effect_loss = LocalEffectLoss(
            lambda_corr=lambda_corr,
            lambda_grad=lambda_grad,
            alpha_r=alpha_r,
        )
        self.semantic_criterion = SemanticPriorLoss(
            lambda_global=lambda_global,
            lambda_local=lambda_local,
            lambda_relation=lambda_relation,
            tau_local=tau_local,
        )
        self.structure_encoder = StructureEncoder(
            feature_dim=structure_feature_dim,
            spatial_size=structure_spatial_size,
        )
        self.structure_relation = NeighborhoodRelation(dilations=structure_dilations)
        self.structure_fusion = nn.Conv2d(
            structure_feature_dim + self.structure_relation.relation_dim,
            structure_feature_dim, kernel_size=1,
        )
        self.structure_criterion = StructurePriorLoss(
            lambda_relation=lambda_struct_relation,
            lambda_contrast=lambda_struct_contrast,
            lambda_equiv=lambda_struct_equiv,
            tau_contrast=tau_struct_contrast,
        )

        self.content_loss_weight = float(content_loss_weight)
        self.deg_loss_weight = float(deg_loss_weight)
        self.structure_loss_weight = float(structure_loss_weight)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def semantic_config(self):
        criterion = self.semantic_criterion
        return {
            "lambda_global": criterion.lambda_global,
            "lambda_local": criterion.lambda_local,
            "lambda_relation": criterion.lambda_relation,
            "tau_local": criterion.tau_local,
        }

    def structure_config(self):
        return self.structure_criterion.config(
            self.structure_encoder,
            self.structure_relation,
            self.structure_loss_weight,
        )

    @torch.no_grad()
    def encode_teacher(self, image: torch.Tensor):
        return encode_semantic(self.teacher, image)

    def encode_student(self, image: torch.Tensor):
        return encode_semantic(self.student, image)

    @torch.no_grad()
    def get_semantic_prior(self, image_lq: torch.Tensor):
        was_training = self.student.training
        if was_training:
            self.student.eval()
        global_feature, patch_feature = self.encode_student(image_lq)
        if was_training:
            self.student.train()
        return {
            "global": global_feature,
            "local": patch_feature,
            "tokens": torch.cat([global_feature.unsqueeze(1), patch_feature], dim=1),
        }

    @torch.no_grad()
    def get_structure_prior(self, image_lq: torch.Tensor):
        return encode_structure(
            self.structure_encoder,
            self.structure_relation,
            self.structure_fusion,
            image_lq,
        )

    def forward(
        self,
        img_gt: torch.Tensor,
        img_lq: torch.Tensor,
        return_embeddings: bool = True,
        raw_gt: torch.Tensor = None,
        raw_lq: torch.Tensor = None,
        source_valid: torch.Tensor = None,
        full_structure_validation: bool = True,
    ) -> Dict[str, Any]:
        if raw_gt is None or raw_lq is None:
            raise ValueError("Structural relation learning requires registered raw RGB GT/LQ")
        if source_valid is None:
            source_valid = torch.ones_like(raw_gt[:, :1])
        source_valid = source_valid.to(device=raw_gt.device, dtype=raw_gt.dtype)

        # Structural prior: GT/LQ share the same trainable encoder.
        structure_raw_gt = raw_gt * source_valid
        structure_raw_lq = raw_lq * source_valid
        structure_gt, structure_lq = encode_structure_pair(
            self.structure_encoder, self.structure_relation, self.structure_fusion,
            structure_raw_gt, structure_raw_lq,
        )
        structure_terms = self.structure_criterion(
            structure_raw_gt, structure_raw_lq,
            structure_gt, structure_lq, source_valid,
            self.structure_encoder, self.structure_relation,
            self.structure_fusion, encode_structure_pair,
            full_equivariance=full_structure_validation,
        )

        # Semantic prior: frozen GT teacher supervises the LQ student.
        teacher_global, teacher_patch = self.encode_teacher(img_gt)
        student_global, student_patch = self.encode_student(img_lq)
        semantic_terms = self.semantic_criterion(
            student_global, teacher_global, student_patch, teacher_patch
        )

        # Degradation prior: the paired GT/LQ target supervises an LQ-only encoder.
        target = self.effect_builder(raw_gt, raw_lq, source_valid)
        prediction = self.effect_encoder(raw_lq)
        effect_terms = self.effect_loss(prediction, target)

        outputs = dict(structure_terms)
        outputs.update({
            name: semantic_terms[name]
            for name in ("loss_sem_global", "loss_sem_local", "loss_sem_relation")
        })
        outputs["loss_sem_total"] = semantic_terms["loss_sem_total"]
        outputs.update({name: effect_terms[name] for name in ("L_d", "L_m", "L_r")})
        outputs["loss_deg"] = effect_terms["loss"] * self.deg_loss_weight
        outputs["loss_total"] = (
            semantic_terms["loss_sem_total"] * self.content_loss_weight
            + outputs["loss_deg"]
            + structure_terms["loss_struct_total"] * self.structure_loss_weight
        )

        if return_embeddings:
            outputs["teacher_global"] = teacher_global.detach()
            outputs["student_global"] = student_global
        return outputs
