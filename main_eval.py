import ast
import os

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from AnimalDataset import AnimalDataset, SerengetiAnimalDataset
from generate_model_results import generate_model_results
from model import load_model, get_transform, get_df, get_df_s


def xvii(*args):
  return os.path.join(os.getcwd(), "17", *args)

def s(*args):
  return os.path.join(os.getcwd(), "serengeti", *args)


def _std(values):
  clean = [float(v) for v in values if not pd.isna(v)]
  if not clean:
    return np.nan
  if len(clean) == 1:
    return 0.0
  return float(np.std(clean, ddof=1))


def _mean(values):
  clean = [float(v) for v in values if not pd.isna(v)]
  if not clean:
    return np.nan
  return float(np.mean(clean))


def _format_metric(mean_value, err_value):
  if pd.isna(mean_value):
    return ""
  if pd.isna(err_value):
    return f"{mean_value:.4f}"
  return f"{mean_value:.4f} +/- {err_value:.4f}"


def _extract_entropies(entropy_results):
  return np.array([row[0] for row in entropy_results], dtype=float)


def _compute_entropy_bin_edges(entropy_results_list, n_bins, upper_buffer=0.0004):
  if n_bins < 1:
    raise ValueError("n_bins must be at least 1.")
  if upper_buffer < 0 or upper_buffer >= 1:
    raise ValueError("upper_buffer must be in the range [0, 1).")

  entropy_chunks = []
  for entropy_results_arrays, _ in entropy_results_list:
    for entropy_results in entropy_results_arrays:
      entropies = _extract_entropies(entropy_results)
      if len(entropies):
        entropy_chunks.append(entropies)

  if not entropy_chunks:
    raise ValueError("Cannot compute entropy bins from empty entropy results.")

  entropies = np.concatenate(entropy_chunks)
  if len(entropies) == 0:
    raise ValueError("Cannot compute entropy bins from an empty sample array.")

  if upper_buffer > 0:
    cutoff = float(np.quantile(entropies, 1 - upper_buffer))
    entropies = entropies[entropies <= cutoff]
    if len(entropies) == 0:
      raise ValueError("upper_buffer excluded all entropy samples.")

  min_entropy = float(np.min(entropies))
  max_entropy = float(np.max(entropies))
  if min_entropy == max_entropy:
    return np.array([min_entropy, max_entropy], dtype=float)
  return np.linspace(min_entropy, max_entropy, n_bins + 1, dtype=float)


def export_entropy_accuracy_csv(entropy_results_list, save_path, n_bins=2, upper_buffer=0.0005):
  """
  Export overall and per-bin accuracies for grouped entropy results to CSV.

  Args:
    entropy_results_list: List of tuples (list_of_entropy_result_arrays, label)
      where each entropy result array is a list of (entropy, correct) tuples.
    save_path: CSV output path
    n_bins: Number of equal-width bins spanning the global minimum and
      maximum entropy values.
    upper_buffer: Fraction of highest-entropy samples to exclude from
      the per-bin analysis and bin edge calculation.
  """
  if not entropy_results_list:
    raise ValueError("entropy_results_list must not be empty.")

  cutoff = None
  if upper_buffer < 0 or upper_buffer >= 1:
    raise ValueError("upper_buffer must be in the range [0, 1).")
  if upper_buffer > 0:
    all_entropies = []
    for entropy_results_arrays, _ in entropy_results_list:
      for entropy_results in entropy_results_arrays:
        entropies = _extract_entropies(entropy_results)
        if len(entropies):
          all_entropies.append(entropies)
    if not all_entropies:
      raise ValueError("Cannot compute upper_buffer cutoff from empty entropy results.")
    cutoff = float(np.quantile(np.concatenate(all_entropies), 1 - upper_buffer))

  bin_edges = _compute_entropy_bin_edges(entropy_results_list, n_bins, upper_buffer=upper_buffer)
  if len(bin_edges) == 2 and bin_edges[0] == bin_edges[1]:
    bin_specs = [(
      f"Bin 1 ({bin_edges[0]:.4f})",
      lambda entropies: entropies == bin_edges[0],
    )]
  else:
    bin_specs = []
    for idx in range(len(bin_edges) - 1):
      low = bin_edges[idx]
      high = bin_edges[idx + 1]
      if idx == len(bin_edges) - 2:
        bin_label = f"Bin {idx + 1} ({low:.4f}-{high:.4f}]"
        mask_fn = lambda entropies, low=low, high=high: (entropies >= low) & (entropies <= high)
      else:
        bin_label = f"Bin {idx + 1} [{low:.4f}-{high:.4f})"
        mask_fn = lambda entropies, low=low, high=high: (entropies >= low) & (entropies < high)
      bin_specs.append((bin_label, mask_fn))

  output_rows = [{"Metric": "Overall Accuracy"}]
  for bin_label, _ in bin_specs:
    output_rows.append({"Metric": bin_label})

  for entropy_results_arrays, label in entropy_results_list:
    overall_seed_accuracies = []
    per_bin_seed_accuracies = [[] for _ in bin_specs]

    for entropy_results in entropy_results_arrays:
      entropies = np.array([result[0] for result in entropy_results], dtype=float)
      accuracies = np.array([result[1] for result in entropy_results], dtype=float)

      overall_seed_accuracies.append(float(np.mean(accuracies)) if len(accuracies) else np.nan)

      if cutoff is not None and len(entropies):
        keep_mask = entropies <= cutoff
        entropies = entropies[keep_mask]
        accuracies = accuracies[keep_mask]

      for idx, (_, mask_fn) in enumerate(bin_specs):
        mask = mask_fn(entropies)
        if np.any(mask):
          per_bin_seed_accuracies[idx].append(float(np.mean(accuracies[mask])))
        else:
          per_bin_seed_accuracies[idx].append(np.nan)

    output_rows[0][label] = _format_metric(
      _mean(overall_seed_accuracies),
      _std(overall_seed_accuracies),
    )

    for idx, seed_values in enumerate(per_bin_seed_accuracies, start=1):
      output_rows[idx][label] = _format_metric(
        _mean(seed_values),
        _std(seed_values),
      )

  os.makedirs(os.path.dirname(save_path), exist_ok=True)
  pd.DataFrame(output_rows).to_csv(save_path, index=False)


def build_test_loader():
  _, species_to_idx = get_df(xvii("dataframes", "ac_consensus_100.csv"))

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

  transform = get_transform(width=300, crop_bottom=66, crop_left=55, crop_top=35)
  vs_test_dataset = AnimalDataset(vs_test_data, img_dir=xvii("ac_verified"), transform=transform)
  vs_testloader = DataLoader(
    vs_test_dataset,
    batch_size=64,
    shuffle=False,
    pin_memory=True,
    num_workers=40, 
    persistent_workers=True, 
    prefetch_factor=4
  )

  return species_to_idx, vs_test_data, vs_testloader

def build_test_loader_s():
  _, species_to_idx = get_df_s(s("dataframes", "training_66gt.csv"))

  vs_test_data = pd.read_csv(s("dataframes", "allowed_gold_captures.csv"))
  vs_test_data["species"] = vs_test_data["Species"]
  vs_test_data["TrueSpecies"] = vs_test_data["Species"]
  vs_test_data["label"] = vs_test_data["Species"].map(species_to_idx)
  vs_test_data["Classifications"] = vs_test_data["Classifications"].apply(
    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
  )
  vs_test_data = vs_test_data[vs_test_data["label"].notna()].reset_index(drop=True)
  vs_test_data["label"] = vs_test_data["label"].astype(int)

  transform = get_transform(width=300, crop_bottom=66, crop_left=55, crop_top=35)
  vs_test_dataset = SerengetiAnimalDataset(vs_test_data, img_dir=s("testing"), transform=transform)
  vs_testloader = DataLoader(
    vs_test_dataset,
    batch_size=64,
    shuffle=False,
    pin_memory=True,
    num_workers=40,
    persistent_workers=True,
    prefetch_factor=4
  )

  return species_to_idx, vs_test_data, vs_testloader


def load_grouped_models(species_to_idx):
  grouped_models = [
    (
      [
        load_model(xvii("models", "seed0_np_66groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-48e.pth"), species_to_idx),
        load_model(xvii("models", "seed1_np_66groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-46e.pth"), species_to_idx),
        load_model(xvii("models", "seed2_np_66groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-51e.pth"), species_to_idx),
      ],
      "17_np_66%",
    ),
    (
      [
        load_model(xvii("models", "seed0_np_90groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-48e.pth"), species_to_idx),
        load_model(xvii("models", "seed1_np_90groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-49e.pth"), species_to_idx),
        load_model(xvii("models", "seed2_np_90groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-42e.pth"), species_to_idx),
      ],
      "17_np_90%",
    ),
    (
      [
        load_model(xvii("models", "seed0_np_100groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-41e.pth"), species_to_idx),
        load_model(xvii("models", "seed1_np_100groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-40e.pth"), species_to_idx),
        load_model(xvii("models", "seed2_np_100groundtruth_80e_lrs-0005-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-42e.pth"), species_to_idx),
      ],
      "17_np_100%",
    ),
    (
      [
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed0_p_66groundtruth_lrs-0002-5-07_tr-acc-reached-16e.pth"), species_to_idx),
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed1_p_66groundtruth_lrs-0002-5-07_tr-acc-reached-16e.pth"), species_to_idx),
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed2_p_66groundtruth_lrs-0002-5-07_tr-acc-reached-16e.pth"), species_to_idx),
      ],
      "17_p_66%",
    ),
    (
      [
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed0_p_90groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed1_p_90groundtruth_lrs-0002-5-07_tr-acc-reached-12e.pth"), species_to_idx),
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed2_p_90groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"), species_to_idx),
      ],
      "17_p_90%",
    ),
    (
      [
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed0_p_100groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed1_p_100groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "pretrained_first_layer_unchanged_balanced", "seed2_p_100groundtruth_lrs-0002-5-07_tr-acc-reached-11e.pth"), species_to_idx),
      ],
      "17_p_100%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-serengeti66_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-20e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-serengeti66_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-21e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-serengeti66_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-19e.pth"), species_to_idx),
      ],
      "p-from-serengeti66_66%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-serengeti66_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-16e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-serengeti66_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-18e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-serengeti66_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-16e.pth"), species_to_idx),
      ],
      "p-from-serengeti66_90%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-serengeti66_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-16e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-serengeti66_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-15e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-serengeti66_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-14e.pth"), species_to_idx),
      ],
      "p-from-serengeti66_100%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-serengeti100_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-18e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-serengeti100_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-18e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-serengeti100_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-18e.pth"), species_to_idx),
      ],
      "p-from-serengeti100_66%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-serengeti100_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-17e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-serengeti100_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-16e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-serengeti100_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-16e.pth"), species_to_idx),
      ],
      "p-from-serengeti100_90%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-serengeti100_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-14e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-serengeti100_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-16e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-serengeti100_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-15e.pth"), species_to_idx),
      ],
      "p-from-serengeti100_100%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-p-serengeti66_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-p-serengeti66_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-p-serengeti66_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth"), species_to_idx),
      ],
      "p-from-p-serengeti66_66%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-p-serengeti66_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-p-serengeti66_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-7e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-p-serengeti66_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-6e.pth"), species_to_idx),
      ],
      "p-from-p-serengeti66_90%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-p-serengeti66_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-6e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-p-serengeti66_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-7e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-p-serengeti66_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-7e.pth"), species_to_idx),
      ],
      "p-from-p-serengeti66_100%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-p-serengeti100_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-p-serengeti100_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-p-serengeti100_66groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-11e.pth"), species_to_idx),
      ],
      "p-from-p-serengeti100_66%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-p-serengeti100_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-9e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-p-serengeti100_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-7e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-p-serengeti100_90groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-9e.pth"), species_to_idx),
      ],
      "p-from-p-serengeti100_90%",
    ),
    (
      [
        load_model(xvii("models", "from_serengeti", "seed0_p-from-p-serengeti100_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-7e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed1_p-from-p-serengeti100_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-8e.pth"), species_to_idx),
        load_model(xvii("models", "from_serengeti", "seed2_p-from-p-serengeti100_100groundtruth_lrs-0002-5-07_rn50_tr-acc-reached-8e.pth"), species_to_idx),
      ],
      "p-from-p-serengeti100_100%",
    ),
  ]

  return grouped_models

def _load_models(path_builder, species_to_idx, path_specs):
  return [
    load_model(path_builder("models", *path_spec), species_to_idx)
    for path_spec in path_specs
  ]


def load_grouped_models_s(species_to_idx):
  return [
    (_load_models(s, species_to_idx, [
        ("seed0_np_66groundtruth_lrs-0005-5-07-new_tr-acc-reached-23e.pth",),
        ("seed1_np_66groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth",),
        ("seed2_np_66groundtruth_lrs-0005-5-07-new_tr-acc-reached-23e.pth",),
      ]),
     "s_np_66%"),
    (_load_models(s, species_to_idx, [
        ("seed0_np_90groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth",),
        ("seed1_np_90groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth",),
        ("seed2_np_90groundtruth_lrs-0005-5-07-new_tr-acc-reached-25e.pth",),
      ]),
     "s_np_90%"),
    (_load_models(s, species_to_idx, [
        ("seed0_np_100groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth",),
        ("seed1_np_100groundtruth_lrs-0005-5-07-new_tr-acc-reached-19e.pth",),
        ("seed2_np_100groundtruth_lrs-0005-5-07-new_tr-acc-reached-21e.pth",),
      ]),
     "s_np_100%"),
    (_load_models(s, species_to_idx, [
        ("pretrained_first_layer_unchanged", "seed0_p_66groundtruth_lrs-0002-5-07-new_tr-acc-reached-11e.pth"),
        ("pretrained_first_layer_unchanged", "seed1_p_66groundtruth_lrs-0002-5-07-new_tr-acc-reached-11e.pth"),
        ("pretrained_first_layer_unchanged", "seed2_p_66groundtruth_lrs-0002-5-07-new_tr-acc-reached-12e.pth"),
      ]),
      "s_p_66%"),
    (_load_models(s, species_to_idx, [
        ("pretrained_first_layer_unchanged", "seed0_p_90groundtruth_lrs-0002-5-07-new_tr-acc-reached-8e.pth"),
        ("pretrained_first_layer_unchanged", "seed1_p_90groundtruth_lrs-0002-5-07-new_tr-acc-reached-11e.pth"),
        ("pretrained_first_layer_unchanged", "seed2_p_90groundtruth_lrs-0002-5-07-new_tr-acc-reached-8e.pth"),
      ]),
      "s_p_90%"),
    (_load_models(s, species_to_idx, [
        ("pretrained_first_layer_unchanged", "seed0_p_100groundtruth_lrs-0002-5-07-new_tr-acc-reached-7e.pth"),
        ("pretrained_first_layer_unchanged", "seed1_p_100groundtruth_lrs-0002-5-07-new_tr-acc-reached-8e.pth"),
        ("pretrained_first_layer_unchanged", "seed2_p_100groundtruth_lrs-0002-5-07-new_tr-acc-reached-10e.pth"),
      ]),
      "s_p_100%"),
  ]
  
def load_grouped_unbalanced_models(species_to_idx):
  return [
    (_load_models(xvii, species_to_idx, [
        ("pretrained_first_layer_unchanged_unbalanced", "seed0_p_66groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
        ("pretrained_first_layer_unchanged_unbalanced", "seed1_p_66groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-6e.pth"),
        ("pretrained_first_layer_unchanged_unbalanced", "seed2_p_66groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
      ]),
      "17_unbalanced_p_66%"),
    (_load_models(xvii, species_to_idx, [
        ("pretrained_first_layer_unchanged_unbalanced", "seed0_p_90groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-6e.pth"),
        ("pretrained_first_layer_unchanged_unbalanced", "seed1_p_90groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-10e.pth"),
        ("pretrained_first_layer_unchanged_unbalanced", "seed2_p_90groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-7e.pth"),
      ]),
      "17_unbalanced_p_90%"),
    (_load_models(xvii, species_to_idx, [
        ("pretrained_first_layer_unchanged_unbalanced", "seed0_p_100groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-6e.pth"),
        ("pretrained_first_layer_unchanged_unbalanced", "seed1_p_100groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
        ("pretrained_first_layer_unchanged_unbalanced", "seed2_p_100groundtruth_unbalanced_lrs-0002-5-07_tr-acc-reached-8e.pth"),
      ]),
      "17_unbalanced_p_100%"),
  ]

def load_grouped_unbalanced_models_s(species_to_idx):
  return [
    (_load_models(s, species_to_idx, [
        ("pretrained_unbalanced", "seed0_p_66groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-11e.pth"),
        ("pretrained_unbalanced", "seed1_p_66groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-11e.pth"),
        ("pretrained_unbalanced", "seed2_p_66groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-12e.pth"),
      ]),
      "s_unbalanced_p_66%"),
    (_load_models(s, species_to_idx, [
        ("pretrained_unbalanced", "seed0_p_90groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-9e.pth"),
        ("pretrained_unbalanced", "seed1_p_90groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-8e.pth"),
        ("pretrained_unbalanced", "seed2_p_90groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-11e.pth"),
      ]),
      "s_unbalanced_p_90%"),
    (_load_models(s, species_to_idx, [
        ("pretrained_unbalanced", "seed0_p_100groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-12e.pth"),
        ("pretrained_unbalanced", "seed1_p_100groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-10e.pth"),
        ("pretrained_unbalanced", "seed2_p_100groundtruth_lrs-0002-5-07-new_unbalanced_tr-acc-reached-7e.pth"),
      ]),
      "s_unbalanced_p_100%"),
  ]
  


# species_to_idx, vs_test_data, vs_testloader = build_test_loader()
# grouped_unbalanced_models = load_grouped_unbalanced_models(species_to_idx)

# unbalanced_entropy_results_list = []
# for models, label in grouped_unbalanced_models:
#   entropy_arrays = [
#     generate_model_results(model, vs_testloader, vs_test_data)
#     for model in models
#   ]
#   unbalanced_entropy_results_list.append((entropy_arrays, label))
  

# species_to_idx_s, vs_test_data_s, vs_testloader_s = build_test_loader_s()
# grouped_models_s = load_grouped_models_s(species_to_idx_s)
# grouped_unbalanced_models_s = load_grouped_unbalanced_models_s(species_to_idx_s)

# s_entropy_results_list = []
# for models, label in grouped_models_s:
#   entropy_arrays = [
#     generate_model_results(model, vs_testloader_s, vs_test_data_s)
#     for model in models
#   ]
#   s_entropy_results_list.append((entropy_arrays, label))

# for models, label in grouped_unbalanced_models_s:
#   entropy_arrays = [
#     generate_model_results(model, vs_testloader_s, vs_test_data_s)
#     for model in models
#   ]
#   s_entropy_results_list.append((entropy_arrays, label))


# export_entropy_accuracy_csv(
#   unbalanced_entropy_results_list,
#   save_path=xvii("entropy_results", "unbalanced_entropy_results.csv"),
#   n_bins=5,
#   upper_buffer=0.0004,
# )

# export_entropy_accuracy_csv(
#   s_entropy_results_list,
#   save_path=s("entropy_results", "serengeti_entropy_results.csv"),
#   n_bins=3,
#   upper_buffer=0.001,
# )


# export_entropy_accuracy_csv(
#   entropy_results_list,
#   save_path=xvii("entropy_results", "all_model_entropy_accuracy_summary_3seeds.csv"),
#   n_bins=2,
#   upper_buffer=0.0000,
# )


# export_entropy_accuracy_csv(
#   entropy_results_list,
#   save_path=xvii("entropy_results", "all_model_entropy_accuracy_summary_5_bins_3seeds.csv"),
#   n_bins=5,
#   upper_buffer=0.0004,
# )

# # find sample sizes of each entropy bin

# def entropy_bins_sample_size(entropy_results, n_bins, upper_buffer):
#   if n_bins < 1:
#     raise ValueError("n_bins must be at least 1.")
#   if upper_buffer < 0 or upper_buffer >= 1:
#     raise ValueError("upper_buffer must be in the range [0, 1).")

#   entropy_results = np.asarray(entropy_results)
#   if entropy_results.ndim >= 2:
#     entropies = entropy_results[:, 0].astype(float)
#   else:
#     entropies = entropy_results.astype(float)

#   if upper_buffer > 0:
#     cutoff = float(np.quantile(entropies, 1 - upper_buffer))
#     entropies = entropies[entropies <= cutoff]

#   if len(entropies) == 0:
#     raise ValueError("Cannot compute entropy bins from an empty sample array after applying upper_buffer.")

#   min_entropy = float(np.min(entropies))
#   max_entropy = float(np.max(entropies))
#   if min_entropy == max_entropy:
#     return [len(entropies)]

#   bin_edges = np.linspace(min_entropy, max_entropy, n_bins + 1, dtype=float)
#   bin_counts = []
#   for idx in range(len(bin_edges) - 1):
#     low = bin_edges[idx]
#     high = bin_edges[idx + 1]
#     if idx == len(bin_edges) - 2:
#       mask = (entropies >= low) & (entropies <= high)
#     else:
#       mask = (entropies >= low) & (entropies < high)
#     bin_counts.append(int(np.sum(mask)))

#   return bin_counts 

# print(entropy_bins_sample_size(unbalanced_entropy_results_list[0][0][0], n_bins=5, upper_buffer=0.0004))
# print(entropy_bins_sample_size(s_entropy_results_list[0][0][0], n_bins=3, upper_buffer=0.001))
