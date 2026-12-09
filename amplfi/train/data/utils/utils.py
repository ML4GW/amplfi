import torch


class ZippedDataset(torch.utils.data.IterableDataset):
    def __init__(self, *datasets):
        super().__init__()
        self.datasets = datasets

    def __len__(self):
        lengths = []
        for dset in self.datasets:
            try:
                lengths.append(len(dset))
            except Exception as e:
                raise e from None
        return min(lengths)

    def __iter__(self):
        return zip(*self.datasets, strict=False)


class RankZeroValidationLoader:
    def __init__(self, loader, num_batches):
        self.loader = loader
        self.num_batches = num_batches

    def __len__(self):
        # Lightning skips the epoch hooks if the reported length is zero.
        return self.num_batches

    def __iter__(self):
        return iter(self.loader)
