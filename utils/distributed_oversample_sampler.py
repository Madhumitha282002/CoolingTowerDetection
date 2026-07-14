import torch
from torch.utils.data import Sampler
import math
import numpy as np

class DistributedOversampleSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, pos_indices=None, pos_fraction=0.4):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.epoch = 0
        self.pos_indices = pos_indices  # List of indices of positive samples
        self.pos_fraction = pos_fraction
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        # Oversample positives
        indices = np.arange(len(self.dataset))
        if self.pos_indices is not None:
            num_pos = int(self.pos_fraction * self.total_size)
            num_neg = self.total_size - num_pos
            pos_samples = np.random.choice(self.pos_indices, num_pos, replace=True)
            neg_indices = list(set(indices) - set(self.pos_indices))
            neg_samples = np.random.choice(neg_indices, num_neg, replace=True)
            indices = np.concatenate([pos_samples, neg_samples])
        else:
            indices = np.random.choice(indices, self.total_size, replace=True)
        if self.shuffle:
            np.random.shuffle(indices)
        # Subsample for this replica
        indices = indices[self.rank:self.total_size:self.num_replicas]
        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch
