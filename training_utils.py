import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights
import pandas as pd
from PIL import Image
from pathlib import Path
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import random
from collections import defaultdict
import ast
import os
from eval_utils import *
from AnimalDataset import AnimalDataset
from generate_model_results import generate_model_results, generate_model_results_wrong_and_different
from model import load_model, get_transform, get_df, device, get_pretrained_model, train, evaluate, print_image, split, AugmentedDataset
from heatmap import print_heatmap_normalized
from plot_accuracy_trends import  compare_models, compare_models_n_wrong_different, plot_entropy_scatter_simple, plot_entropy_vs_accuracy
import torch
import random
import numpy as np

def xix(*args):
  return os.path.join(os.getcwd(), "19", *args)

def xvii(*args):
  return os.path.join(os.getcwd(), "17", *args)

def xiii(*args):
  return os.path.join(os.getcwd(), "13", *args)


def train_and_eval(model, trainloader, testloader, name, results_folder, epochs=10, lr=0.001, use_scheduler=False, validation_intervals=1, use_data_augmentation=True, continue_training=False, previous_epochs=0, balance_dataset_flag=True, step_size=5, gamma=0.5, loss_target=0, accuracy_target=1, idx_to_species=None, df_lookup=None, train_df_lookup=None, seed_offset=0, AugmentedDatasetClass=AugmentedDataset):
  """
  Trains the model, evaluates on validation data, and saves metrics and heatmap images to results folder.
  Uses eval_metrics and get_metrics logic from eval_utils.py.
  """
  train(
    model, trainloader, epochs=epochs, name=name, loss_target=loss_target, accuracy_target=accuracy_target, training_accuracy_target=0.97, lr=lr,
    use_scheduler=use_scheduler, validation_loader=testloader, validation_intervals=validation_intervals,
    use_data_augmentation=use_data_augmentation, continue_training=continue_training, previous_epochs=previous_epochs,
    balance_dataset_flag=balance_dataset_flag, step_size=step_size, gamma=gamma, seed_offset=seed_offset, AugmentedDatasetClass=AugmentedDatasetClass
  )
  
  
  # eval  
  if train_df_lookup is not None and False:
      from eval_utils import eval_metrics
      train_metrics, train_confusion_matrix = eval_metrics(model, trainloader, idx_to_species, device)
      results_dir = os.path.join(os.getcwd(), "serengeti", "results", "pretrained_first_layer_unchanged", results_folder)
      os.makedirs(results_dir, exist_ok=True)
      import pandas as pd
      train_overall_accuracy = None
      if 'all' in train_metrics and 'accuracy' in train_metrics['all']:
          train_overall_accuracy = train_metrics['all']['accuracy']
      train_metrics_rows = []
      for species, vals in train_metrics.items():
          if species == 'all':
              continue
          row = {'Species': species}
          for k in ['precision', 'recall', 'f1']:
              v = vals.get(k, None)
              row[k.capitalize()] = f"{v:.4f}" if v is not None else "-"
          train_metrics_rows.append(row)
      train_metrics_df = pd.DataFrame(train_metrics_rows)
      for col in ['Total', 'Accuracy']:
          if col in train_metrics_df.columns:
              train_metrics_df = train_metrics_df.drop(columns=[col])
      fig, ax = plt.subplots(figsize=(min(12, 2+len(train_metrics_df)*0.5), 1.2+len(train_metrics_df)*0.4))
      ax.axis('off')
      if train_overall_accuracy is not None:
          ax.text(0.5, 1.08, f"Overall Accuracy: {train_overall_accuracy*100:.2f}%", fontsize=14, ha='center', va='center', transform=ax.transAxes)
      tbl = ax.table(cellText=train_metrics_df.values, colLabels=train_metrics_df.columns, loc='center', cellLoc='center')
      tbl.auto_set_font_size(False)
      tbl.set_fontsize(12)
      tbl.scale(1.2, 1.2)
      plt.title(f"Training Metrics: {name}", fontsize=14, pad=20)
      train_metrics_path = os.path.join(results_dir, f"training_metrics_{name}.png")
      plt.savefig(train_metrics_path, bbox_inches='tight')
      plt.close(fig)
      train_heatmap_path = os.path.join(results_dir, f"training_heatmap_{name}.png")
      print_heatmap_normalized(train_confusion_matrix, idx_to_species, train_heatmap_path)
      print(f"Training metrics saved to {train_metrics_path}")
      print(f"Training heatmap saved to {train_heatmap_path}")
  

def train_with_ground_truth(ground_truth, seed_offset):
    """
    Train a model using a specified ground truth consensus level ("100", "90", "66").
    Stops early if training accuracy or validation plateau is reached, or at 80 epochs.
    """
    
    # Keep data-related seeds fixed for reproducible split/balancing
    random.seed(42)  # Data balancing (random.choices) - FIXED
    np.random.seed(42)  # NumPy operations - FIXED
    
    # Vary augmentation and model seeds with seed_offset
    torch.manual_seed(42 + seed_offset)  # Data augmentation + model - VARIES
    torch.cuda.manual_seed(42 + seed_offset) if torch.cuda.is_available() else None  # CUDA - VARIES
    print(f"Seeds set: random/np=42 (fixed), torch/cuda=42+{seed_offset}={42+seed_offset} (varies)")

    
    df, species_to_idx = get_df(xvii("dataframes",f"ac_consensus_{ground_truth}.csv"))
    transform = get_transform(width=300, crop_bottom=66, crop_left=55, crop_top=35)
    dataset = AnimalDataset(df, img_dir=xvii("ac_consensus"), transform=transform)

    train_test_split_ratio = 1
    train_size = int(train_test_split_ratio * len(dataset))
    test_size = len(dataset) - train_size

    g_split = torch.Generator().manual_seed(5) # fixed
    g_dataloader = torch.Generator().manual_seed(5 + seed_offset) # varies
    train_indices, test_indices = split(dataset, train_test_split_ratio, generator=g_split)
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)

    def worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed)
        random.seed(seed)

    trainloader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=55,
        worker_init_fn=worker_init_fn,
        persistent_workers=True,
        prefetch_factor=3,
        generator=g_dataloader
    )
    
    df_lookup = dataset.df.iloc[test_dataset.indices].reset_index(drop=True)
    train_df_lookup = dataset.df.iloc[train_dataset.indices].reset_index(drop=True)
    idx_to_species = {idx: species for species, idx in species_to_idx.items()}
    
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    # model.conv1 = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
    model.fc = nn.Linear(model.fc.in_features, len(species_to_idx))
    model = model.to(device)
      
    train_and_eval(
        model,
        trainloader,
        None,
        name=f"seed{seed_offset}_p_{ground_truth}groundtruth_unbalanced_lrs-0002-5-07",
        results_folder=f"seed{seed_offset}_p_{ground_truth}groundtruth_unbalanced_lrs-0002-5-07_07",
        epochs=80,
        lr=0.002,
        use_scheduler=True,
        validation_intervals=1,
        use_data_augmentation=True,
        continue_training=False,
        previous_epochs=0,
        balance_dataset_flag=False,
        step_size=5,
        gamma=0.7,
        loss_target=0,
        accuracy_target=1,
        idx_to_species=idx_to_species,
        df_lookup=df_lookup,
        train_df_lookup=train_df_lookup,
        seed_offset=seed_offset
    )
    