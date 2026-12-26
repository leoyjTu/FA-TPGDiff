import torch
from torch.utils.data.distributed import DistributedSampler


class DistIterSampler(DistributedSampler):
    """Repeat independently shuffled, non-overlapping distributed partitions."""

    def __init__(self, dataset, num_replicas=None, rank=None, ratio=100,
                 batch_size=None):
        if int(ratio) <= 0:
            raise ValueError("DistIterSampler ratio must be positive")
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=True,
            seed=0,
            drop_last=True,
        )
        self.ratio = int(ratio)
        if batch_size is None or int(batch_size) <= 0:
            raise ValueError("DistIterSampler needs a positive per-rank batch_size")
        self.batch_size = int(batch_size)
        self.samples_per_repeat = (self.num_samples // self.batch_size) * self.batch_size
        if self.samples_per_repeat == 0:
            raise ValueError("Dataset is smaller than one global distributed batch")
        self.total_size_per_repeat = self.samples_per_repeat * self.num_replicas
        self.num_samples = self.samples_per_repeat * self.ratio
        self.total_size = self.total_size_per_repeat * self.ratio

    def __iter__(self):
        indices = []
        for repeat_index in range(self.ratio):
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch * self.ratio + repeat_index)
            repeat_indices = torch.randperm(
                len(self.dataset), generator=generator).tolist()
            rank_indices = repeat_indices[
                self.rank:self.total_size_per_repeat:self.num_replicas]
            if len(rank_indices) != self.samples_per_repeat:
                raise RuntimeError("Distributed sampler produced an invalid rank partition")
            indices.extend(rank_indices)
        return iter(indices)
