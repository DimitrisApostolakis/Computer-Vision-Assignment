import torch
from torch.utils.tensorboard import SummaryWriter

from tqdm.auto import tqdm

from typing import Tuple, Dict, List
from collections import defaultdict

from datetime import datetime

import os

import matplotlib.pyplot as plt

from modular.utils import denorm

def create_writer(experiment_name: str,
                  model_name: str,
                  desc: str = None) -> SummaryWriter:

    timestamp = datetime.now().strftime("%Y-%m-%d")

    if desc:
        log_dir = os.path.join("runs", timestamp, experiment_name, model_name, desc)
    else:
        log_dir = os.path.join("runs", timestamp, experiment_name, model_name)

    print(f" [INFO] Created SummaryWriter, saving to: {log_dir}...")
    return SummaryWriter(log_dir=log_dir)

def accuracy_from_logits(logits: torch.Tensor,
                         targets: torch.LongTensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

def train_step(model: torch.nn.Module,
                     data_loader: torch.utils.data.DataLoader,
                     loss_fn: torch.nn.Module,
                     optimizer: torch.optim.Optimizer,
                     device: torch.device,
                     max_batch = None) -> Tuple[float, float]:

    train_loss, train_acc, total_count = 0, 0, 0

    model.train()

    for batch, (X, y) in enumerate(data_loader):

        if max_batch is not None and batch > max_batch:
            break

        X, y = X.to(device), y.to(device)
        bs = X.size(0)


        y_pred = model(X)

        loss = loss_fn(y_pred, y)

        train_acc += accuracy_from_logits(y_pred.detach(), y) * bs
        train_loss += loss.item() * bs

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_count += bs


    return train_loss / total_count, train_acc / total_count


def test_step(model: torch.nn.Module,
                 data_loader: torch.utils.data.DataLoader,
                 loss_fn: torch.nn.Module,
                 device: torch.device,
                 max_batch = None) -> Tuple[float, float]:

    test_loss, test_acc, total_count = 0, 0, 0
    model.eval()

    with torch.inference_mode():
        for batch, (X, y) in enumerate(data_loader):

            if max_batch is not None and batch > max_batch:
                break

            X, y = X.to(device), y.to(device)

            bs = X.size(0)

            y_pred = model(X)

            loss = loss_fn(y_pred, y)

            test_acc += accuracy_from_logits(y_pred.detach(), y) * bs
            test_loss += loss.item() * bs

            total_count += bs

    return test_loss / total_count, test_acc / total_count


def train(model: torch.nn.Module,
          train_dataloader: torch.utils.data.DataLoader,
          test_dataloader: torch.utils.data.DataLoader,
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          input_shape: torch.Size,
          writer: SummaryWriter,
          device: torch.device) -> Dict[str, List]:

    results = defaultdict(list)

    dummy = torch.randn(*input_shape).to(device)
    writer.add_graph(model=model, input_to_model=dummy)

    for epoch in tqdm(range(1, epochs+1), desc=f"Training for {epochs} Epochs"):

        print(f"Epoch {epoch}\n---------")

        train_loss, train_acc = train_step(model, train_dataloader, loss_fn, optimizer, device)
        test_loss, test_acc = test_step(model, test_dataloader, loss_fn, device)

        print(f"Train loss: {train_loss:.5f} | Train accuracy: {train_acc * 100:.2f}%")
        print(f"Test loss: {test_loss:.5f} | Test accuracy: {test_acc * 100:.2f}%\n")

        results["training_loss"].append(train_loss)
        results["training_accuracy"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_accuracy"].append(test_acc)

        writer.add_scalars(main_tag = "Loss", tag_scalar_dict = {"train_loss": train_loss,
                                                                 "test_loss": test_loss}, global_step=epoch)

        writer.add_scalars(main_tag="Accuracy", tag_scalar_dict={"train_acc": train_acc,"test_acc": test_acc}, global_step=epoch)

    writer.close()

    return results

def evaluation(model: torch.nn.Module,
               data: list | torch.utils.data.DataLoader,
               device: torch.device):
    pred_probs = []
    model.eval()

    with torch.inference_mode():
        if isinstance(data, list):
            for sample in tqdm(data, desc="Making predictions..."):

                sample = torch.unsqueeze(sample, dim=0).to(device)

                pred_logit = model(sample)

                pred_prob = torch.softmax(pred_logit.squeeze(), dim=0)

                pred_probs.append(pred_prob.cpu())
            return torch.stack(pred_probs)

        else:
            for X, _ in tqdm(data, desc="Making predictions..."):

                X = X.to(device)
                pred_logit = model(X)
                pred_prob = torch.softmax(pred_logit, dim=1).argmax(dim=1)
                pred_probs.append(pred_prob.cpu())

            return torch.cat(pred_probs)

def visualize_predictions(y_pred_tensor: torch.Tensor,
                          test_samples: list,
                          test_labels: list,
                          mean: tuple,
                          std: tuple,
                          class_names: list):

    predictions = y_pred_tensor.argmax(dim=1)


    plt.figure(figsize=(10,10))
    nrows = 3
    ncols = 3

    for i, sample in enumerate(test_samples):
        sample = denorm(sample, mean, std)
        sample = sample.permute(1, 2, 0)
        plt.subplot(nrows, ncols, i+1)

        plt.imshow(sample.squeeze())

        pred_label = class_names[predictions[i]]

        truth_label = class_names[test_labels[i]]

        title_text = f"Pred: {pred_label} | Truth: {truth_label}"

        if pred_label == truth_label:
            plt.title(title_text, fontsize=10, c="g")
        else:
            plt.title(title_text, fontsize=10, c="r")
        plt.axis(False)

    counter = sum(p1 == p2 for p1, p2 in zip(predictions, test_labels))
    print(f"Accuaracy for the 9 samples: {counter/len(predictions) * 100:.3f}%")
