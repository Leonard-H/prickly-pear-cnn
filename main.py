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
from AnimalDataset import AnimalDataset
from generate_model_results import generate_model_results, generate_model_results_wrong_and_different, generate_full_model_results
from model import load_model, get_transform, get_df, device, get_pretrained_model, train, evaluate, print_image, split
from heatmap import print_heatmap_normalized
# from plot_accuracy_trends import  compare_models
import torch
import random
import numpy as np
from training_utils import train_with_ground_truth, train_and_eval
from heatmap import print_species_accuracy_heatmap

def xix(*args):
  return os.path.join(os.getcwd(), "19", *args)

def xvii(*args):
  return os.path.join(os.getcwd(), "17", *args)

def xiii(*args):
  return os.path.join(os.getcwd(), "13", *args)

df_train, species_to_idx = get_df(xvii("dataframes", "ac_consensus_100.csv"))
idx_to_species = {idx: species for species, idx in species_to_idx.items()}

vs_test_data = pd.read_csv(xvii("dataframes", "ac_verified_0j.csv"))
vs_test_data["TrueSpecies"] = vs_test_data["TrueSpecies"].apply(
  lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)
vs_test_data["species"] = vs_test_data["TrueSpecies"].apply(lambda x: x[0])
vs_test_data["label"] = vs_test_data["species"].map(species_to_idx)
vs_test_data["Classifications"] = vs_test_data["Classifications"].apply(
  lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)
vs_test_data = vs_test_data[vs_test_data["label"].notna()].reset_index(drop=True)
vs_test_data["label"] = vs_test_data["label"].astype(int)

vol_metrics, vol_cm = eval_volunteer_metrics(vs_test_data)

transform = get_transform(width=300, crop_bottom=66, crop_left=55, crop_top=35)
vs_test_dataset = AnimalDataset(vs_test_data, img_dir=xvii("ac_verified"), transform=transform)
vs_testloader = DataLoader(
  vs_test_dataset,
  batch_size=64,
  shuffle=False,
  pin_memory=True,
  num_workers=40,
  persistent_workers=True,
  prefetch_factor=3,
)

regular_models = {
  "66%": [
    load_model(
      xvii("models", "seed0_np_66groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-48e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "seed1_np_66groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-46e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "seed2_np_66groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-51e.pth"),
      species_to_idx
    ),
  ],
  "90%": [
    load_model(
      xvii("models", "seed0_np_90groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-48e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "seed1_np_90groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-49e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "seed2_np_90groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-42e.pth"),
      species_to_idx
    ),
  ],
  "100%": [
    load_model(
      xvii("models", "seed0_np_100groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-41e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "seed1_np_100groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-40e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "seed2_np_100groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-42e.pth"),
      species_to_idx
    ),
  ],
}

balanced_pretrained_models = {
  "66%": [
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed0_p_66groundtruth_lrs-0002-5-07_tr-acc-reached-16e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed1_p_66groundtruth_lrs-0002-5-07_tr-acc-reached-16e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed2_p_66groundtruth_lrs-0002-5-07_tr-acc-reached-16e.pth"),
      species_to_idx
    ),
  ],
  "90%": [
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed0_p_90groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed1_p_90groundtruth_lrs-0002-5-07_tr-acc-reached-12e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed2_p_90groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"),
      species_to_idx
    ),
  ],
  "100%": [
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed0_p_100groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed1_p_100groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_balanced", "seed2_p_100groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"),
      species_to_idx
    ),
  ],
}

unbalanced_pretrained_models = {
  "66%": [
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed0_p_66groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed1_p_66groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-6e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed2_p_66groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
      species_to_idx
    ),
  ],
  "90%": [
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed0_p_90groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-6e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed1_p_90groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-10e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed2_p_90groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-7e.pth"),
      species_to_idx
    ),
  ],
  "100%": [
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed0_p_100groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-6e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed1_p_100groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
      species_to_idx
    ),
    load_model(
      xvii("models", "pretrained_first_layer_unchanged_unbalanced", "seed2_p_100groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
      species_to_idx
    ),
  ]
}

def evaluate_model_group(model_group, group_name):
  metrics_by_label = {}
  confusion_matrices_by_label = {}

  for label, models in model_group.items():
    metrics_by_label[label] = []
    confusion_matrices_by_label[label] = []

    for seed_idx, model in enumerate(models):
      print(f"Evaluating {group_name} {label} seed {seed_idx}")
      metrics, confusion_matrix = eval_metrics(model, vs_testloader, idx_to_species, device)
      metrics_by_label[label].append(metrics)
      confusion_matrices_by_label[label].append(confusion_matrix)
      print(f"{group_name} {label} seed {seed_idx} accuracy: {metrics['all']['accuracy']:.4f}")

  return metrics_by_label, confusion_matrices_by_label


def flatten_seed_metrics(metrics_by_label, group_name):
  metrics_list = []
  model_names = []

  for label in ["100%", "90%", "66%"]:
    for seed_idx, metrics in enumerate(metrics_by_label[label]):
      metrics_list.append(metrics)
      model_names.append(label)

  return metrics_list, model_names


def average_seed_metrics(metrics_by_label, group_name):
  metrics_list = []
  model_names = []

  for label in ["100%", "90%", "66%"]:
    metrics_list.append(average_metrics(metrics_by_label[label]))
    model_names.append(f"{group_name} {label}")

  return metrics_list, model_names


def metrics_accuracy_table(metrics_list, model_names, species_order=None):
  all_species = set()
  for metrics in metrics_list:
    all_species.update(metrics.keys())

  if species_order is None:
    species_list = sorted(all_species)
  else:
    species_list = []
    seen = set()
    for species in species_order:
      if species not in seen:
        species_list.append(species)
        seen.add(species)
    species_list.extend(sorted(all_species - seen))

  rows = []
  for species in species_list:
    row = {"species": species}
    for metrics, model_name in zip(metrics_list, model_names):
      metric = metrics.get(species, {})
      row[model_name] = metric.get("accuracy") if species == "all" else metric.get("recall")
    rows.append(row)

  return pd.DataFrame(rows)


def print_and_save_average_model_numbers(metrics_list, model_names, save_path):
  species_order = [
    "all",
    "impala",
    "guineafowlvulturine",
    "zebraplains",
    "dikdik",
    "elephant",
    "zebragrevys",
    "baboon",
    "giraffe",
    "guineafowlhelmeted",
    "buffalo",
    "birdother",
    "hare",
    "hippo",
    "livestock",
    "vervetmonkey",
    "camel",
    "warthog",
  ]
  table = metrics_accuracy_table(metrics_list, model_names, species_order=species_order)
  table.to_csv(save_path, index=False)
  print("\nAverage model raw accuracy/recall numbers:")
  print(table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
  print(f"\nSaved average model raw numbers to {save_path}")


# Evaluate regular, balanced pretrained, and unbalanced pretrained models across all three random seeds
# regular_metrics, regular_cms = evaluate_model_group(regular_models, "Regular")
balanced_pretrained_metrics, balanced_pretrained_cms = evaluate_model_group(
  balanced_pretrained_models,
  "Balanced pretrained"
)
unbalanced_pretrained_metrics, unbalanced_pretrained_cms = evaluate_model_group(
  unbalanced_pretrained_models,
  "Unbalanced pretrained"
)

# regular_seed_metrics, regular_seed_names = flatten_seed_metrics(regular_metrics, "Regular")
# balanced_pretrained_seed_metrics, balanced_pretrained_seed_names = flatten_seed_metrics(
#   balanced_pretrained_metrics,
#   "Balanced pretrained"
# )
# unbalanced_pretrained_seed_metrics, unbalanced_pretrained_seed_names = flatten_seed_metrics(
#   unbalanced_pretrained_metrics,
#   "Unbalanced pretrained"
# )

# regular_average_metrics, regular_average_names = average_seed_metrics(regular_metrics, "Regular")
# balanced_pretrained_average_metrics, balanced_pretrained_average_names = average_seed_metrics(
#   balanced_pretrained_metrics,
#   "Balanced pretrained"
# )
# unbalanced_pretrained_average_metrics, unbalanced_pretrained_average_names = average_seed_metrics(
#   unbalanced_pretrained_metrics,
#   "Unbalanced pretrained"
# )

# average_metrics_list = (
#   regular_average_metrics
#   + balanced_pretrained_average_metrics
#   + unbalanced_pretrained_average_metrics
#   + [vol_metrics]
# )
# average_model_names = (
#   regular_average_names
#   + balanced_pretrained_average_names
#   + unbalanced_pretrained_average_names
#   + ["Volunteer"]
# )
# print_and_save_average_model_numbers(
#   average_metrics_list,
#   average_model_names,
#   xvii("average_model_raw_numbers.csv")
# )

export_normalized_confusion_matrix(average_confusion_matrix(balanced_pretrained_cms["100%"]), idx_to_species, "17/confusion_matrix_balanced_pretrained_100%.csv")

export_normalized_confusion_matrix(average_confusion_matrix(unbalanced_pretrained_cms["66%"]), idx_to_species, "17/confusion_matrix_unbalanced_pretrained_66%.csv")
export_normalized_confusion_matrix(average_confusion_matrix(unbalanced_pretrained_cms["100%"]), idx_to_species, "17/confusion_matrix_unbalanced_pretrained_100%.csv")
