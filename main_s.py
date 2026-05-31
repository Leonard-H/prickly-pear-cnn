import os
from matplotlib.legend_handler import HandlerTuple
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
from AnimalDataset import SerengetiAnimalDataset, AugmentedSerengetiDataset
from generate_model_results import generate_model_results, generate_model_results_wrong_and_different
from model import load_model, get_transform, get_df_s, device, get_pretrained_model, train, evaluate, print_image, split
from heatmap import print_heatmap_normalized
from plot_accuracy_trends import compare_models, compare_models_n_wrong_different, plot_entropy_scatter_simple, plot_entropy_vs_accuracy
import torch
import random
import numpy as np
from training_utils import train_and_eval
from heatmap import print_species_accuracy_heatmap


def s(*args):
  return os.path.join(os.getcwd(), "serengeti", *args)

def train_with_ground_truth_s(gt, seed_offset):
  random.seed(42)  # Data balancing (random.choices) - FIXED
  np.random.seed(42)  # NumPy operations - FIXED

  # Vary augmentation and model seeds with seed_offset
  torch.manual_seed(42 + seed_offset)  # Data augmentation + model - VARIES
  torch.cuda.manual_seed(42 + seed_offset) if torch.cuda.is_available() else None  # CUDA - VARIES
  print(f"Seeds set: random/np=42 (fixed), torch/cuda=42+{seed_offset}={42+seed_offset} (varies)")


  df, species_to_idx = get_df_s(s("dataframes",f"training_{gt}gt.csv"))

  # Load all_images.csv and merge to get image names
  all_images_df = pd.read_csv(s("dataframes", "all_images.csv"))
  df = df.merge(all_images_df, on='CaptureEventID', how='left')
  
  transform = get_transform(width=300, crop_bottom=100, original_height=1536,original_width=2048)
  dataset = SerengetiAnimalDataset(df, img_dir=s("training"), transform=transform)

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
    num_workers=60,
    worker_init_fn=worker_init_fn,
    persistent_workers=True,
    prefetch_factor=3,
    generator=g_dataloader
  )

  df_lookup = dataset.df.iloc[test_dataset.indices].reset_index(drop=True)
  train_df_lookup = dataset.df.iloc[train_dataset.indices].reset_index(drop=True)
  idx_to_species = {idx: species for species, idx in species_to_idx.items()}
    
  model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
  # model = resnet50(weights=None)
  # model.conv1 = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
  model.fc = nn.Linear(model.fc.in_features, len(species_to_idx))
  model = model.to(device)
    
  train_and_eval(
    model,
    trainloader,
    None,
    name=f"seed{seed_offset}_p_{gt}groundtruth_lrs-0002-5-07-new_unbalanced",
    results_folder=f"seed{seed_offset}_p_{gt}groundtruth_lrs-0002-5-07-new_unbalanced",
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
    seed_offset=seed_offset,
    AugmentedDatasetClass=AugmentedSerengetiDataset
  )
  
 
df, species_to_idx = get_df_s(s("dataframes","training_66gt.csv"))
idx_to_species = {idx: species for species, idx in species_to_idx.items()}

transform = get_transform(width=300, crop_bottom=100, original_height=1536,original_width=2048)

vs_test_data = pd.read_csv(s("dataframes", "allowed_gold_captures.csv"))
vs_test_data["species"] = vs_test_data["Species"]
vs_test_data["TrueSpecies"] = vs_test_data["Species"]
vs_test_data["label"] = vs_test_data["Species"].map(species_to_idx)
vs_test_data["Classifications"] = vs_test_data["Classifications"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

subset_size = int(len(vs_test_data) * 1 ) # can edit number to just take random fraction of expert verified dataset
vs_test_data_subset = vs_test_data.sample(n=subset_size, random_state=42).reset_index(drop=True)
print(f"Using subset: {len(vs_test_data_subset)} samples out of {len(vs_test_data)}")

vs_test_dataset = SerengetiAnimalDataset(vs_test_data_subset, img_dir=s("testing"), transform=transform)
vs_testloader = DataLoader(vs_test_dataset, batch_size=64, shuffle=True, pin_memory=True, num_workers=25, persistent_workers=True, prefetch_factor=4)

vol_metrics, vol_cm = eval_volunteer_metrics(vs_test_data)

# Create a non-shuffled loader for predictions to maintain index alignment
vs_testloader_no_shuffle = DataLoader(vs_test_dataset, batch_size=64, shuffle=False, pin_memory=True, num_workers=25, persistent_workers=True, prefetch_factor=4)


model_66gt_p_unbalanced_0 = load_model(s("models", "pretrained_unbalanced", "seed0_p_66groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-11e.pth"), species_to_idx)
model_66gt_p_unbalanced_1 = load_model(s("models", "pretrained_unbalanced", "seed1_p_66groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-11e.pth"), species_to_idx)
model_66gt_p_unbalanced_2 = load_model(s("models", "pretrained_unbalanced", "seed2_p_66groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-12e.pth"), species_to_idx)

model_90gt_p_unbalanced_0 = load_model(s("models", "pretrained_unbalanced", "seed0_p_90groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-9e.pth"), species_to_idx)
model_90gt_p_unbalanced_1 = load_model(s("models", "pretrained_unbalanced", "seed1_p_90groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-8e.pth"), species_to_idx)
model_90gt_p_unbalanced_2 = load_model(s("models", "pretrained_unbalanced", "seed2_p_90groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-11e.pth"), species_to_idx)

model_100gt_p_unbalanced_0 = load_model(s("models", "pretrained_unbalanced", "seed0_p_100groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-12e.pth"), species_to_idx)
model_100gt_p_unbalanced_1 = load_model(s("models", "pretrained_unbalanced", "seed1_p_100groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-10e.pth"), species_to_idx)
model_100gt_p_unbalanced_2 = load_model(s("models", "pretrained_unbalanced", "seed2_p_100groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-7e.pth"), species_to_idx)


model_66gt_0 = load_model(s("models", "seed0_np_66groundtruth_lrs-0005-5-07-new_tr-acc-reached-23e.pth"), species_to_idx)
model_66gt_1 = load_model(s("models", "seed1_np_66groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth"), species_to_idx)
model_66gt_2 = load_model(s("models", "seed2_np_66groundtruth_lrs-0005-5-07-new_tr-acc-reached-23e.pth"), species_to_idx)

model_90gt_0 = load_model(s("models", "seed0_np_90groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth"), species_to_idx)
model_90gt_1 = load_model(s("models", "seed1_np_90groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth"), species_to_idx)
model_90gt_2 = load_model(s("models", "seed2_np_90groundtruth_lrs-0005-5-07-new_tr-acc-reached-25e.pth"), species_to_idx)

model_100gt_0 = load_model(s("models", "seed0_np_100groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth"), species_to_idx)
model_100gt_1 = load_model(s("models", "seed1_np_100groundtruth_lrs-0005-5-07-new_tr-acc-reached-19e.pth"), species_to_idx)
model_100gt_2 = load_model(s("models", "seed2_np_100groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth"), species_to_idx)

model_66gt_p_0 = load_model(s("models", "pretrained_first_layer_unchanged", "seed0_p_66groundtruth_lrs-0002-5-07-new_tr-acc-reached-11e.pth"), species_to_idx)
model_66gt_p_1 = load_model(s("models", "pretrained_first_layer_unchanged", "seed1_p_66groundtruth_lrs-0002-5-07-new_tr-acc-reached-11e.pth"), species_to_idx)
model_66gt_p_2 = load_model(s("models", "pretrained_first_layer_unchanged", "seed2_p_66groundtruth_lrs-0002-5-07-new_tr-acc-reached-12e.pth"), species_to_idx)

model_90gt_p_0 = load_model(s("models", "pretrained_first_layer_unchanged", "seed0_p_90groundtruth_lrs-0002-5-07-new_tr-acc-reached-8e.pth"), species_to_idx)
model_90gt_p_1 = load_model(s("models", "pretrained_first_layer_unchanged", "seed1_p_90groundtruth_lrs-0002-5-07-new_tr-acc-reached-11e.pth"), species_to_idx)
model_90gt_p_2 = load_model(s("models", "pretrained_first_layer_unchanged", "seed2_p_90groundtruth_lrs-0002-5-07-new_tr-acc-reached-8e.pth"), species_to_idx)

model_100gt_p_0 = load_model(s("models", "pretrained_first_layer_unchanged", "seed0_p_100groundtruth_lrs-0002-5-07-new_tr-acc-reached-7e.pth"), species_to_idx)
model_100gt_p_1 = load_model(s("models", "pretrained_first_layer_unchanged", "seed1_p_100groundtruth_lrs-0002-5-07-new_tr-acc-reached-8e.pth"), species_to_idx)
model_100gt_p_2 = load_model(s("models", "pretrained_first_layer_unchanged", "seed2_p_100groundtruth_lrs-0002-5-07-new_tr-acc-reached-10e.pth"), species_to_idx)


not_pretrained_balanced_models = {
  "100%": [model_100gt_0, model_100gt_1, model_100gt_2],
  "90%": [model_90gt_0, model_90gt_1, model_90gt_2],
  "66%": [model_66gt_0, model_66gt_1, model_66gt_2],
}
pretrained_balanced_models = {
  "100%": [model_100gt_p_0, model_100gt_p_1, model_100gt_p_2],
  "90%": [model_90gt_p_0, model_90gt_p_1, model_90gt_p_2],
  "66%": [model_66gt_p_0, model_66gt_p_1, model_66gt_p_2],
}
pretrained_unbalanced_models = {
  "100%": [model_100gt_p_unbalanced_0, model_100gt_p_unbalanced_1, model_100gt_p_unbalanced_2],
  "90%": [model_90gt_p_unbalanced_0, model_90gt_p_unbalanced_1, model_90gt_p_unbalanced_2],
  "66%": [model_66gt_p_unbalanced_0, model_66gt_p_unbalanced_1, model_66gt_p_unbalanced_2],
}

serengeti_species_order = [
  "all",
  "wildebeest",
  "zebra",
  "buffalo",
  "gazelleThomsons",
  "hartebeest",
  "giraffe",
  "warthog",
  "elephant",
  "impala",
  "gazelleGrants",
  "hippopotamus",
  "hyenaSpotted",
  "guineaFowl",
  "lion",
  "baboon",
  "ostrich",
]


def evaluate_average_metrics_for_group(model_group, group_name):
  averaged_metrics = []
  model_names = []

  for label, models in model_group.items():
    seed_metrics = []
    for seed_idx, model in enumerate(models):
      print(f"Evaluating {group_name} {label} seed {seed_idx}")
      metrics, _ = eval_metrics(model, vs_testloader, idx_to_species, device)
      seed_metrics.append(metrics)
      print(f"{group_name} {label} seed {seed_idx} accuracy: {metrics['all']['accuracy']:.4f}")

    averaged_metrics.append(average_metrics(seed_metrics))
    model_names.append(f"{group_name} {label}")

  return averaged_metrics, model_names


def average_recall_table(metrics_list, model_names, species_order):
  rows = []
  for species in species_order:
    row = {"species": species}
    for metrics, model_name in zip(metrics_list, model_names):
      metric = metrics.get(species, {})
      row[model_name] = metric.get("accuracy") if species == "all" else metric.get("recall")
    rows.append(row)
  return pd.DataFrame(rows)


not_pretrained_balanced_metrics, not_pretrained_balanced_names = evaluate_average_metrics_for_group(
  not_pretrained_balanced_models,
  "Not pretrained balanced"
)
pretrained_balanced_metrics, pretrained_balanced_names = evaluate_average_metrics_for_group(
  pretrained_balanced_models,
  "Pretrained balanced"
)
pretrained_unbalanced_metrics, pretrained_unbalanced_names = evaluate_average_metrics_for_group(
  pretrained_unbalanced_models,
  "Pretrained unbalanced"
)

average_metrics_list = (
  not_pretrained_balanced_metrics
  + pretrained_balanced_metrics
  + pretrained_unbalanced_metrics
  + [vol_metrics]
)
average_model_names = (
  not_pretrained_balanced_names
  + pretrained_balanced_names
  + pretrained_unbalanced_names
  + ["Volunteer"]
)

average_recall_numbers = average_recall_table(
  average_metrics_list,
  average_model_names,
  serengeti_species_order
)
average_recall_numbers_path = s("serengeti_average_species_recall_accuracy.csv")
average_recall_numbers.to_csv(average_recall_numbers_path, index=False)
print("\nAverage species recall accuracy:")
print(average_recall_numbers.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
print(f"\nSaved average species recall accuracy to {average_recall_numbers_path}")

# compare_models(
#   [
#     ([results_66gt_0, results_66gt_1, results_66gt_2], "66% ground truth"),
#     ([results_90gt_0, results_90gt_1, results_90gt_2], "90% ground truth"),
#     ([results_100gt_0, results_100gt_1, results_100gt_2], "100% ground truth"),
#   ],
#   upper_buffer=0.001,
#   save_path=s("serengeti_entropy_first-layer-kept.png"),
#   n_bins=3,
#   entropy_results_pretrained_list=[
#     [results_66gt_p_0, results_66gt_p_1, results_66gt_p_2],
#     [results_90gt_p_0, results_90gt_p_1, results_90gt_p_2],
#     [results_100gt_p_0, results_100gt_p_1, results_100gt_p_2],[]
#   ],
# )



# # find out which serengeti seed is best to decide which models to transfer from

# def average_results(results): return np.mean(results, axis=0)[1]

# print(f"66gt_np, 0: {average_results(results_66gt_0)}, 1: {average_results(results_66gt_1)}, 2: {average_results(results_66gt_2)}")
# print(f"90gt_np, 0: {average_results(results_90gt_0)}, 1: {average_results(results_90gt_1)}, 2: {average_results(results_90gt_2)}")
# print(f"100gt_np, 0: {average_results(results_100gt_0)}, 1: {average_results(results_100gt_1)}, 2: {average_results(results_100gt_2)}")

# print(f"66gt_p, 0: {average_results(results_66gt_p_0)}, 1: {average_results(results_66gt_p_1)}, 2: {average_results(results_66gt_p_2)}")
# print(f"90gt_p, 0: {average_results(results_90gt_p_0)}, 1: {average_results(results_90gt_p_1)}, 2: {average_results(results_90gt_p_2)}")
# print(f"100gt_p, 0: {average_results(results_100gt_p_0)}, 1: {average_results(results_100gt_p_1)}, 2: {average_results(results_100gt_p_2)}")
