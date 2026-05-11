"""CIFAR-10 Long-Tailed dataset utilities for FixMatch."""

from __future__ import annotations

import logging
import math
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image
from torchvision import datasets, transforms

from .randaugment import RandAugmentMC

logger = logging.getLogger(__name__)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2471, 0.2435, 0.2616)


def get_cifar10(
    args,
    root: str,
    l_samples: Sequence[int],
    u_samples: Sequence[int],
) -> Tuple["CIFAR10SSL", "CIFAR10SSL", datasets.CIFAR10]:
    """Build the labeled / unlabeled / test datasets.

    ``l_samples[i]`` and ``u_samples[i]`` are the number of labeled and
    unlabeled samples to draw from class ``i``.
    """
    transform_labeled = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(
            size=32,
            padding=int(32 * 0.125),
            padding_mode="reflect",
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])
    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    ])

    base_dataset = datasets.CIFAR10(root, train=True, download=True)
    train_labeled_idxs, train_unlabeled_idxs = train_split(
        args, base_dataset.targets, l_samples, u_samples,
    )

    train_labeled_dataset = CIFAR10SSL(
        root, train_labeled_idxs, train=True, transform=transform_labeled,
    )
    train_unlabeled_dataset = CIFAR10SSL(
        root, train_unlabeled_idxs, train=True,
        transform=TransformFixMatch(mean=CIFAR10_MEAN, std=CIFAR10_STD),
    )
    test_dataset = datasets.CIFAR10(
        root, train=False, transform=transform_val, download=True,
    )

    return train_labeled_dataset, train_unlabeled_dataset, test_dataset


def train_split(
    args,
    labels: Sequence[int],
    n_labeled_per_class: Sequence[int],
    n_unlabeled_per_class: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Split CIFAR-10 indices into labeled and unlabeled subsets per class."""
    labels = np.asarray(labels)
    train_labeled_idxs: List[int] = []
    train_unlabeled_idxs: List[int] = []

    for i in range(args.num_classes):
        idxs = np.where(labels == i)[0]
        train_labeled_idxs.extend(idxs[: n_labeled_per_class[i]])
        train_unlabeled_idxs.extend(
            idxs[n_labeled_per_class[i]: n_labeled_per_class[i] + n_unlabeled_per_class[i]]
        )

    if args.expand_labels or args.num_labeled < args.batch_size:
        num_expand = math.ceil(args.batch_size * args.eval_step / max(1, args.num_labeled))
        train_labeled_idxs = np.hstack([train_labeled_idxs for _ in range(num_expand)])
        train_unlabeled_idxs = np.hstack([train_unlabeled_idxs for _ in range(num_expand)])

    train_labeled_idxs = np.asarray(train_labeled_idxs)
    train_unlabeled_idxs = np.asarray(train_unlabeled_idxs)

    np.random.shuffle(train_labeled_idxs)
    np.random.shuffle(train_unlabeled_idxs)

    return train_labeled_idxs, train_unlabeled_idxs


class TransformFixMatch:
    """Return both the weak and the strong augmentation of an image."""

    def __init__(self, mean, std) -> None:
        self.weak = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(
                size=32, padding=int(32 * 0.125), padding_mode="reflect",
            ),
        ])
        self.strong = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(
                size=32, padding=int(32 * 0.125), padding_mode="reflect",
            ),
            RandAugmentMC(n=2, m=10),
        ])
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def __call__(self, x):
        return self.normalize(self.weak(x)), self.normalize(self.strong(x))


class CIFAR10SSL(datasets.CIFAR10):
    """A CIFAR-10 wrapper that exposes only the requested indices."""

    def __init__(
        self,
        root: str,
        indexs,
        train: bool = True,
        transform=None,
        target_transform=None,
        download: bool = False,
    ) -> None:
        super().__init__(
            root,
            train=train,
            transform=transform,
            target_transform=target_transform,
            download=download,
        )
        if indexs is not None:
            self.data = self.data[indexs]
            self.targets = np.asarray(self.targets)[indexs]

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


DATASET_GETTERS = {
    "cifar10": get_cifar10,
}
