from mlxtend.plotting import plot_confusion_matrix
from torchmetrics import ConfusionMatrix

import torch

from torchvision import datasets

import random

import numpy as np

from pathlib import Path

def set_seeds(device: torch.device = None, seed: int = 42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device and device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):

    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)

    model_save_path = target_dir_path / model_name
    print(f" [INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)

def denorm(img_tensor, mean, std):

    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    return img_tensor * std_t + mean_t


def confusion(test_set: datasets,
              class_names: list,
              y_pred_tensor: torch.Tensor):

    y_true = torch.tensor(test_set.targets)
    confmat = ConfusionMatrix(num_classes=len(class_names), task="multiclass")
    confmat_tensor = confmat(preds=y_pred_tensor, target=y_true)

    return confmat_tensor
