import os

from torchvision import datasets, transforms

import torch
from torch.utils.data import DataLoader

from typing import Tuple

NUM_WORKERS = 2 if os.name != "nt" else 0

def create_dataloaders(train_data: torch.utils.data.Dataset,
                       test_data: torch.utils.data.Dataset,
                       batch_size: int,
                       device: torch.device,
                       num_workers: int = NUM_WORKERS) -> Tuple[DataLoader, DataLoader]:

    pin = (device == "cuda")

    training_loader = DataLoader(train_data, batch_size=batch_size,num_workers=num_workers, shuffle=True, pin_memory=pin)
    test_loader = DataLoader(test_data, batch_size=batch_size,num_workers=num_workers, shuffle=False, pin_memory=pin)


    return training_loader, test_loader
