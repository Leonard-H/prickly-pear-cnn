import csv
import os
import random
from matplotlib import pyplot as plt
from matplotlib.legend_handler import HandlerTuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50

from AnimalDataset import AnimalDataset
from model import get_df, get_transform, split, device
from training_utils import train_and_eval


def s(*args):
  return os.path.join(os.getcwd(), "serengeti", *args)


def xvii(*args):
  return os.path.join(os.getcwd(), "17", *args)


def build_prickly_pear_model_from_serengeti_checkpoint(serengeti_checkpoint_path, pp_num_classes):
  """
  Load a Serengeti non-pretrained checkpoint (16 classes), then adapt to
  prickly pear model shape (17 classes) by replacing first and final layers.
  """
  # Source architecture (Serengeti training setup)
  source_model = resnet50(weights=None)
  source_model.conv1 = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
  source_model.fc = nn.Linear(source_model.fc.in_features, 16)

  source_state = torch.load(serengeti_checkpoint_path, map_location="cpu")
  source_model.load_state_dict(source_state)

  # Target architecture (Prickly Pear training setup)
  target_model = resnet50(weights=None)
  target_model.conv1 = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
  target_model.fc = nn.Linear(target_model.fc.in_features, pp_num_classes)

  # Transfer all compatible weights except replaced head.
  source_dict = source_model.state_dict()
  target_dict = target_model.state_dict()

  transferred = 0
  skipped = []
  for k, v in source_dict.items():
      if k.startswith("fc."):
          skipped.append(k)
          continue
      if k in target_dict and target_dict[k].shape == v.shape:
          target_dict[k] = v
          transferred += 1
      else:
          skipped.append(k)

  target_model.load_state_dict(target_dict)
  print(f"Loaded checkpoint: {serengeti_checkpoint_path}")
  print(f"Transferred {transferred} tensors from Serengeti model.")
  if skipped: print(f"Skipped {len(skipped)} tensors (shape/key mismatch), including final layer.")

  return target_model.to(device)


def train_prickly_pear_from_serengeti(ground_truth, serengeti_ground_truth, seed_offset, serengeti_checkpoint_path):
  # Keep data-related seeds fixed for reproducible split/balancing
  random.seed(42)
  np.random.seed(42)

  # Vary model and augmentation randomness by seed_offset
  torch.manual_seed(42 + seed_offset)
  if torch.cuda.is_available():
    torch.cuda.manual_seed(42 + seed_offset)
  print(
    f"Seeds set: random/np=42 (fixed), torch/cuda=42+{seed_offset}={42 + seed_offset} (varies)"
  )

  # Prickly pear dataset setup
  df, species_to_idx = get_df(xvii("dataframes", f"ac_consensus_{ground_truth}_balanced_700.csv"))
  transform = get_transform(width=300, crop_bottom=66, crop_left=55, crop_top=35)
  dataset = AnimalDataset(df, img_dir=xvii("ac_consensus"), transform=transform)

  train_test_split_ratio = 1
  g_split = torch.Generator().manual_seed(5)
  g_dataloader = torch.Generator().manual_seed(5 + seed_offset)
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
    generator=g_dataloader,
  )

  df_lookup = dataset.df.iloc[test_dataset.indices].reset_index(drop=True)
  train_df_lookup = dataset.df.iloc[train_dataset.indices].reset_index(drop=True)
  idx_to_species = {idx: species for species, idx in species_to_idx.items()}

  model = build_prickly_pear_model_from_serengeti_checkpoint(
    serengeti_checkpoint_path=serengeti_checkpoint_path,
    pp_num_classes=len(species_to_idx),
  )

  train_and_eval(
    model,
    trainloader,
    None,
    name=f"seed{seed_offset}_p-from-p-serengeti{serengeti_ground_truth}_{ground_truth}groundtruth_lrs-0002-5-07_rn50",
    results_folder=f"seed{seed_offset}_p-from-p-serengeti{serengeti_ground_truth}_{ground_truth}groundtruth_lrs-0002-5-07_rn50",
    epochs=80,
    lr=0.002,
    use_scheduler=True,
    validation_intervals=1,
    use_data_augmentation=True,
    continue_training=False,
    previous_epochs=0,
    balance_dataset_flag=True,
    step_size=5,
    gamma=0.7,
    loss_target=0,
    accuracy_target=1,
    idx_to_species=idx_to_species,
    df_lookup=df_lookup,
    train_df_lookup=train_df_lookup,
    seed_offset=seed_offset,
  )
  
  
for seed_offset in range(3):
  for ground_truth in ["66", "90", "100"]:
    train_prickly_pear_from_serengeti(
      ground_truth=ground_truth,
      serengeti_ground_truth="66",
      seed_offset=seed_offset,
      serengeti_checkpoint_path=s("models", "pretrained_first_layer_unchanged", "seed2_p_66groundtruth_lrs-0002-5-07-new_tr-acc-reached-12e.pth"),
    )

    train_prickly_pear_from_serengeti(
      ground_truth=ground_truth,
      serengeti_ground_truth="100",
      seed_offset=seed_offset,
      serengeti_checkpoint_path=s("models", "pretrained_first_layer_unchanged", "seed1_p_100groundtruth_lrs-0002-5-07-new_tr-acc-reached-8e.pth"),
    )



# ---- Evaluate 17/models/from_serengeti checkpoints on test data ----
import ast
import pandas as pd
from eval_utils import eval_metrics, display_metrics
from generate_model_results import generate_model_results
from model import load_model
# from plot_accuracy_trends import compare_models

def compare_models(entropy_results_list, bin_method='equal_width', n_bins=5, upper_buffer=0, save_path='compare_models_entropy_vs_accuracy.png', entropy_results_pretrained_list=None,colour_symbol_offset=0):
  """
  Compare multiple models using binned accuracy vs entropy analysis.

  Args:
    entropy_results_list: List of tuples (entropy_results, label)
      - entropy_results: List of tuples (entropy, correct) for one model or a list of such arrays (multiple runs)
      - label: String label for the model
    bin_method: ignored (bins are equal-width as requested)
    n_bins: Number of bins to use
    upper_buffer: ignored (user requested to remove it)
    entropy_results_pretrained_list: Optional list of comparison-group results arranged as an array of arrays.
      - If provided, must be the same structure/ordering as entropy_results_list: one entry per model label, where each entry
        is a list/array of entropy_results arrays (different seeds/runs) or a single array. Each will be merged across seeds
        and binned the same way as the primary results. Comparison-group points are plotted to the right and as outlined markers.
  """
  
  first_entry = entropy_results_list[0][0]
  if isinstance(first_entry, list) and len(first_entry) > 0 and isinstance(first_entry[0], (list, tuple)):
    sample_array = first_entry[0]
  else:
    sample_array = first_entry

  entropies_sample = np.array([r[0] for r in sample_array])
  if len(entropies_sample) == 0:
    raise ValueError("First sample array is empty; cannot compute bins.")

  if upper_buffer and upper_buffer > 0:
    cutoff = np.quantile(entropies_sample, 1 - upper_buffer)
    entropies_sample_for_bins = entropies_sample[entropies_sample <= cutoff]
  else:
    cutoff = None
    entropies_sample_for_bins = entropies_sample

  bins = np.linspace(entropies_sample_for_bins.min(), entropies_sample_for_bins.max(), n_bins + 1)

  # Prepare bin centers, counts and labels (counts come from the sample_array)
  bin_centers = []
  bin_counts = []
  bin_labels = []
  for i in range(len(bins) - 1):
    if i == len(bins) - 2:
      mask = (entropies_sample >= bins[i]) & (entropies_sample <= bins[i + 1])
    else:
      mask = (entropies_sample >= bins[i]) & (entropies_sample < bins[i + 1])
    bin_centers.append((bins[i] + bins[i + 1]) / 2)
    bin_counts.append(np.sum(mask))
    bin_labels.append(f'{bins[i]:.2f}-{bins[i+1]:.2f}')

  fig, ax = plt.subplots(1, 1, figsize=(9, 6))
  ax_twin = ax.twinx()

  # Plot sample size bars (from first array)
  bars = ax_twin.bar(
    range(len(bin_centers)), bin_counts,
    width=0.7, alpha=0.25, color='gray', label='Sample Size', zorder=1)
  ax_twin.set_ylabel('Sample Count', fontsize=20)
  ax_twin.tick_params(labelsize=14)


  # For each model, merge arrays, sort by entropy, bin merged data and compute mean & stderr
  # colors = plt.cm.tab10.colors
  
  # just when four points per entropy
  colors = list(plt.cm.tab10.colors)
  # yellow = colors.pop(1)
  # red = colors.pop(3)
  # colors = [red] + colors 
  
  print(colors)
  
  markers = [
    # 'v', 
    'o', 
    's', 
    '^', 'D', 'v', '<', '>', 'p', '*', 'h'
  ]  # Different markers for each model
  handles = []
  labels = []

  x_base = np.arange(len(bin_centers))
  offset = 0.15  # horizontal offset for non-pretrained vs pretrained

  # Helper to merge inputs that might be list-of-arrays or single array
  def _merge_input(entropy_results):
    if isinstance(entropy_results, list) and len(entropy_results) > 0 and isinstance(entropy_results[0], (list, tuple)):
      merged = []
      for arr in entropy_results:
        merged.extend(arr)
    else:
      merged = list(entropy_results)
    return merged

  for idx, (entropy_results, model_label) in enumerate(entropy_results_list):
    merged = _merge_input(entropy_results)

    if len(merged) == 0:
      bin_accuracies = [np.nan] * len(bin_centers)
      bin_stds = [np.nan] * len(bin_centers)
    else:
      entropies_all = np.array([r[0] for r in merged])
      accuracies_all = np.array([r[1] for r in merged])

      # Apply upper_buffer cutoff if requested (based on sample array cutoff computed earlier)
      if cutoff is not None and len(entropies_all) > 0:
        keep_mask = entropies_all <= cutoff
        entropies_all = entropies_all[keep_mask]
        accuracies_all = accuracies_all[keep_mask]

      order = np.argsort(entropies_all)
      entropies_all = entropies_all[order]
      accuracies_all = accuracies_all[order]

      bin_accuracies = []
      bin_stds = []
      for i in range(len(bins) - 1):
        if i == len(bins) - 2:
          mask = (entropies_all >= bins[i]) & (entropies_all <= bins[i + 1])
        else:
          mask = (entropies_all >= bins[i]) & (entropies_all < bins[i + 1])
        vals = accuracies_all[mask]
        if len(vals) > 0:
          bin_accuracies.append(np.mean(vals))
          bin_stds.append(np.std(vals) / np.sqrt(len(vals)))
        else:
          bin_accuracies.append(np.nan)
          bin_stds.append(np.nan)

    # X positions: shift non-pretrained slightly left
    x_positions = x_base - offset if entropy_results_pretrained_list is not None else x_base

    # Plot primary group (filled markers)
    line = ax.errorbar(
      x_positions, bin_accuracies, yerr=bin_stds,
      fmt=markers[(idx+colour_symbol_offset) % len(markers)], color=colors[(idx+colour_symbol_offset) % len(colors)], capsize=5, label=model_label, zorder=2, markersize=8)
    handles.append(line)
    labels.append(model_label)

    # If comparison-group results are provided for this same model index, plot them outlined to the right
    if entropy_results_pretrained_list is not None:
      # Find corresponding pretrained entry by index
      try:
        pretrained_entry = entropy_results_pretrained_list[idx]
      except Exception:
        pretrained_entry = None

      if pretrained_entry is not None:
        merged_pre = _merge_input(pretrained_entry)
        if len(merged_pre) == 0:
          pre_bin_accuracies = [np.nan] * len(bin_centers)
          pre_bin_stds = [np.nan] * len(bin_centers)
        else:
          entropies_pre = np.array([r[0] for r in merged_pre])
          accuracies_pre = np.array([r[1] for r in merged_pre])

          if cutoff is not None and len(entropies_pre) > 0:
            keep_mask = entropies_pre <= cutoff
            entropies_pre = entropies_pre[keep_mask]
            accuracies_pre = accuracies_pre[keep_mask]

          order_pre = np.argsort(entropies_pre)
          entropies_pre = entropies_pre[order_pre]
          accuracies_pre = accuracies_pre[order_pre]

          pre_bin_accuracies = []
          pre_bin_stds = []
          for i in range(len(bins) - 1):
            if i == len(bins) - 2:
              mask = (entropies_pre >= bins[i]) & (entropies_pre <= bins[i + 1])
            else:
              mask = (entropies_pre >= bins[i]) & (entropies_pre < bins[i + 1])
            vals = accuracies_pre[mask]
            if len(vals) > 0:
              pre_bin_accuracies.append(np.mean(vals))
              pre_bin_stds.append(np.std(vals) / np.sqrt(len(vals)))
            else:
              pre_bin_accuracies.append(np.nan)
              pre_bin_stds.append(np.nan)

        # X positions for comparison group: shift to the right
        x_positions_pre = x_base + offset
        # Plot comparison group as outlined markers (no facecolor)
        from matplotlib.lines import Line2D
        pre_line = ax.errorbar(
          x_positions_pre, pre_bin_accuracies, yerr=pre_bin_stds,
          fmt=markers[(idx+colour_symbol_offset) % len(markers)], color=colors[(idx+colour_symbol_offset) % len(colors)], capsize=5,
          markeredgecolor=colors[(idx+colour_symbol_offset) % len(colors)], markerfacecolor='none', label=None, zorder=3, markersize=8)
        # Do not add separate label entries for comparison-group per-model; we'll append a legend note below

  ax.set_xlabel('Entropy Bins', fontsize=20)
  ax.set_ylabel('Model Accuracy on Test Set', fontsize=20)
  ax.set_ylim(top=1.0)
  ax.grid(True, alpha=0.3)
  ax.tick_params(labelsize=14)
  ax.set_xticks(range(len(bin_centers)), fontsize=14)
  ax.set_xticklabels(bin_labels, rotation=0, ha='center', fontsize=14)

  # Build legend: one entry per model (from primary-group lines) + a note about comparison-group outline style
  # Extract the first artist from each errorbar container for legend handles
  legend_handles = [h[0] if isinstance(h, tuple) or hasattr(h, '__iter__') else h for h in handles]
  legend_labels = labels

  # If comparison-group results are provided, append two grouped legend entries at the bottom:
  # 1) filled markers -> p-from-p-serengeti100
  # 2) outlined markers -> p-from-p-serengeti66
  if entropy_results_pretrained_list is not None:
    n_symbols = min(3, len(legend_labels))

    filled_handles = []
    outline_handles = []
    for i in range(n_symbols):
      m = markers[(i+colour_symbol_offset) % len(markers)]
      c = colors[(i+colour_symbol_offset) % len(colors)]
      filled_handles.append(
        plt.Line2D([0], [0], marker=m, color=c, markerfacecolor=c, markeredgecolor=c, markersize=8, linestyle='')
      )
      outline_handles.append(
        plt.Line2D([0], [0], marker=m, color=c, markerfacecolor='none', markeredgecolor=c, markersize=8, linestyle='')
      )

    filled_pretrained_handle = tuple(filled_handles)
    pretrained_handle = tuple(outline_handles)

    combined_handles = legend_handles + [filled_pretrained_handle, pretrained_handle]
    combined_labels = legend_labels + ["100% pretr. seren.", "66% pretr. seren."]

    handler_map = {tuple: HandlerTuple(ndivide=None)}
  else:
    combined_handles = legend_handles
    combined_labels = legend_labels
    handler_map = None

  ax.legend(combined_handles, combined_labels, loc='upper right', fontsize=14, handler_map=handler_map)

  plt.tight_layout()
  plt.savefig(save_path, dpi=300, bbox_inches='tight')
  
  

def display_results(metrics):
  return display_metrics(metrics)



# Use consensus mapping to match class indices expected by saved checkpoints.
_df_train_100, _species_to_idx = get_df(xvii("dataframes", "ac_consensus_100.csv"))
_idx_to_species = {idx: species for species, idx in _species_to_idx.items()}

_vs_test_data = pd.read_csv(xvii("dataframes", "ac_verified_0j.csv"))
_vs_test_data["TrueSpecies"] = _vs_test_data["TrueSpecies"].apply(
  lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)
_vs_test_data["species"] = _vs_test_data["TrueSpecies"].apply(lambda x: x[0])
_vs_test_data["label"] = _vs_test_data["species"].map(_species_to_idx)
_vs_test_data["Classifications"] = _vs_test_data["Classifications"].apply(
  lambda x: ast.literal_eval(x) if isinstance(x, str) else x
)
_vs_test_data = _vs_test_data[_vs_test_data["label"].notna()].reset_index(drop=True)
_vs_test_data["label"] = _vs_test_data["label"].astype(int)

_transform = get_transform(width=300, crop_bottom=66, crop_left=55, crop_top=35)
_vs_test_dataset = AnimalDataset(_vs_test_data, img_dir=xvii("ac_verified"), transform=_transform)
_vs_testloader = DataLoader(
  _vs_test_dataset,
  batch_size=64,
  shuffle=False,
  pin_memory=True,
  num_workers=0,
)

# _from_p_serengeti66_model_paths = {
#   "66%": xvii(
#     "models",
#     "from_serengeti",
#     "seed0_p-from-p-serengeti66_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth",
#   ),
#   "90%": xvii(
#     "models",
#     "from_serengeti",
#     "seed0_p-from-p-serengeti66_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-8e.pth",
#   ),
#   "100%": xvii(
#     "models",
#     "from_serengeti",
#     "seed0_p-from-p-serengeti66_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-6e.pth",
#   ),
# }

# _from_p_serengeti100_model_paths = {
#   "66%": xvii(
#     "models",
#     "from_serengeti",
#     "seed0_p-from-p-serengeti100_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth",
#   ),
#   "90%": xvii(
#     "models",
#     "from_serengeti",
#     "seed0_p-from-p-serengeti100_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth",
#   ),
#   "100%": xvii(
#     "models",
#     "from_serengeti",
#     "seed0_p-from-p-serengeti100_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-6e.pth",
#   ),
# }

# _entropy_results_66 = {}
# for _label, _model_path in _from_p_serengeti66_model_paths.items():
#   print(f"\nEvaluating p-from-p-serengeti66 model {_label}: {_model_path}")
#   _model = load_model(_model_path, _species_to_idx)
#   _metrics, _ = eval_metrics(_model, _vs_testloader, _idx_to_species, device)
#   print(display_results(_metrics))
#   _entropy_results_66[_label] = generate_model_results(_model, _vs_testloader, _vs_test_data)

# _entropy_results_100 = {}
# for _label, _model_path in _from_p_serengeti100_model_paths.items():
#   print(f"\nEvaluating p-from-p-serengeti100 model {_label}: {_model_path}")
#   _model = load_model(_model_path, _species_to_idx)
#   _metrics, _ = eval_metrics(_model, _vs_testloader, _idx_to_species, device)
#   print(display_results(_metrics))
#   _entropy_results_100[_label] = generate_model_results(_model, _vs_testloader, _vs_test_data)

# _entropy_plot_path = xvii("from_p_serengeti_entropy_compare_models.png")
# compare_models(
#   [
#     ([_entropy_results_100["66%"]], "66%"),
#     ([_entropy_results_100["90%"]], "90%"),
#     ([_entropy_results_100["100%"]], "100%"),
#   ],
#   entropy_results_pretrained_list=[
#     [_entropy_results_66["66%"]],
#     [_entropy_results_66["90%"]],
#     [_entropy_results_66["100%"]],
#   ],
#   n_bins=5,
#   save_path=_entropy_plot_path,
#   upper_buffer=0.0004
# )
# print(f"\nSaved entropy comparison graphic to: {_entropy_plot_path}")



# with open(xvii("entropy_results","from_serengeti_entropy_results.csv"), "w", newline="") as f:
#   writer = csv.writer(f)
#   writer.writerow(["key", "idx", "v1", "v2"])

#   for key, tuples_list in _entropy_results.items():
#     for idx, t in enumerate(tuples_list):
#       writer.writerow([key, idx, *t])
