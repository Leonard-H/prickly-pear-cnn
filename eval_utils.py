import ast
from collections import defaultdict
import os
import torch
import pandas as pd


def get_metrics(stats):
  metrics = {}

  for species, values in stats.items():
    if species == "all":
      # Overall accuracy is still meaningful (total correct / total predictions)
      accuracy = values["correct"] / values["total"] if values["total"] > 0 else None
      metrics[species] = {
        "accuracy": accuracy,
        "total": values["total"]
      }
    else:
      TP, FP, FN = values["TP"], values["FP"], values["FN"]

      precision = TP / (TP + FP) if (TP + FP) > 0 else None
      recall = TP / (TP + FN) if (TP + FN) > 0 else None
      f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
      )

      metrics[species] = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total": values["total"]
      }
  
  return metrics

def eval_metrics(model, dataloader, idx_to_species, device):
  model.eval()

  stats = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0, "correct": 0, "total": 0})

  # confusion matrix
  num_species = len(idx_to_species)
  confusion_matrix = torch.zeros(num_species, num_species)

  with torch.no_grad():
    for batch_idx, (images, labels) in enumerate(dataloader):
      # print(f"Batch {batch_idx+1}/{len(dataloader)}")
      images, labels = images.to(device), labels.to(device)
      outputs = model(images)
      _, predicted = torch.max(outputs.data, 1)

      for i in range(len(labels)):
        true_idx = labels[i].item()
        pred_idx = predicted[i].item()

        confusion_matrix[true_idx, pred_idx] += 1

        # Use idx_to_species mapping for both true and predicted species
        true_species = idx_to_species[true_idx]
        pred_species = idx_to_species[pred_idx]

        stats["all"]["correct"] += int(pred_idx == true_idx)
        stats["all"]["total"] += 1

        stats[true_species]["correct"] += int(pred_idx == true_idx)
        stats[true_species]["total"] += 1

        if true_idx == pred_idx:
          stats[true_species]["TP"] += 1
        else:
          stats[pred_species]["FP"] += 1
          stats[true_species]["FN"] += 1
  return get_metrics(stats), confusion_matrix

def average_metrics(metrics_list):
  """I 
  Averages metrics dictionaries from multiple models.
  Args:
      metrics_list: List of metrics dicts as returned by get_metrics/eval_metrics.
  Returns:
      Averaged metrics dict in the same format.
  """
  import numpy as np
  from collections import defaultdict

  # Collect all species keys
  all_species = set()
  for metrics in metrics_list:
    all_species.update(metrics.keys())

  averaged = {}

  # Average "all" accuracy
  if "all" in all_species:
    accuracies = [
      m["all"].get("accuracy")
      for m in metrics_list
      if "all" in m and m["all"].get("accuracy") is not None
    ]
    averaged["all"] = {
      "accuracy": np.mean(accuracies) if accuracies else None,
      "total": sum(m["all"].get("total", 0) for m in metrics_list if "all" in m)
    }

  # Average per-species metrics
  for species in all_species:
    if species == "all": continue
    
    recalls = []
    precisions = []
    f1s = []
    totals = []
    for m in metrics_list:
      if species in m:
        if m[species].get("recall") is not None:
          recalls.append(m[species]["recall"])
        if m[species].get("precision") is not None:
          precisions.append(m[species]["precision"])
        if m[species].get("f1") is not None:
          f1s.append(m[species]["f1"])
        totals.append(m[species].get("total", 0))
    averaged[species] = {
      "recall": np.mean(recalls) if recalls else None,
      "precision": np.mean(precisions) if precisions else None,
      "f1": np.mean(f1s) if f1s else None,
      "total": sum(totals)
    }

  return averaged



def eval_volunteer_metrics(df_lookup):
  stats = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0, "correct": 0, "total": 0})

  # First pass: collect all species names seen (true species and volunteer classifications)
  species_set = set()
  for index, row in df_lookup.iterrows():
    true_species = row.get("species")
    if true_species is not None:
      species_set.add(true_species)

    cls = row.get("Classifications")
    # Flatten cls in case it contains nested lists
    if isinstance(cls, list):
      for item in cls:
        if isinstance(item, list):
          for sub in item:
            species_set.add(sub)
        else:
          species_set.add(item)
    elif cls is not None:
      species_set.add(cls)

  # Create stable ordering for species -> index
  species_list = sorted(species_set)
  species_to_idx = {s: i for i, s in enumerate(species_list)}

  # Initialize confusion matrix (true x predicted)
  num_species = len(species_list)
  confusion_matrix = torch.zeros(num_species, num_species, dtype=torch.long)

  # Second pass: populate stats and confusion matrix
  for index, row in df_lookup.iterrows():
    true_species = row["species"]

    cls = row["Classifications"]
    # Flatten cls in case it contains nested lists
    if isinstance(cls, list):
        flat_cls = []
        for item in cls:
            if isinstance(item, list):
                flat_cls.extend(item)
            else:
                flat_cls.append(item)
    else:
        flat_cls = [cls]

    for cl in flat_cls:
        # Update counts
        stats["all"]["correct"] += int(cl == true_species)
        stats["all"]["total"] += 1

        stats[true_species]["correct"] += int(cl == true_species)
        stats[true_species]["total"] += 1

        if cl == true_species:
            stats[true_species]["TP"] += 1
        else:
            stats[cl]["FP"] += 1
            stats[true_species]["FN"] += 1

        # Update confusion matrix
        # Only update if both species are recognized in our map
        if true_species in species_to_idx and cl in species_to_idx:
            t_idx = species_to_idx[true_species]
            p_idx = species_to_idx[cl]
            confusion_matrix[t_idx, p_idx] += 1

  return get_metrics(stats), confusion_matrix

def display_metrics(metrics):
  # Extract overall accuracy if it exists
  overall_accuracy = None
  if 'all' in metrics and 'accuracy' in metrics['all']:
    overall_accuracy = metrics['all']['accuracy']
  
  # Create DataFrame excluding 'all' row, sorted alphabetically by species name
  species_metrics = {k: v for k, v in metrics.items() if k != 'all'}
  
  # If no species metrics, return empty DataFrame
  if not species_metrics:
    if overall_accuracy is not None:
      print(f"Overall accuracy: {overall_accuracy * 100:.1f}%")
      print()
    return pd.DataFrame()
  
  # Sort species alphabetically before creating DataFrame
  sorted_species_metrics = dict(sorted(species_metrics.items()))
  metrics_df = pd.DataFrame.from_dict(sorted_species_metrics, orient='index')
  
  # Keep only the three main columns and format as percentages
  columns_to_keep = ['recall', 'precision', 'f1']
  available_columns = [col for col in columns_to_keep if col in metrics_df.columns]
  
  for col in available_columns:
    metrics_df[col] = metrics_df[col].map(
      lambda x: f'{x * 100:.1f}%' if pd.notnull(x) else ''
    )
  
  # Keep only the available desired columns
  if available_columns:
    metrics_df = metrics_df[available_columns]
  
  # Print overall accuracy at the top
  if overall_accuracy is not None:
    print(f"Overall accuracy: {overall_accuracy * 100:.1f}%")
    print()
  
  return metrics_df


def create_species_divisions_from_classifications(species, classifications_str):
  """
  Create species divisions by calculating n_different and n_wrong from Classifications string.
  
  Args:
    species: The true species for this image
    classifications_str: String representation of volunteer classifications
    
  Returns:
    List of division names for this species/image
  """
  from plot_accuracy_trends import flatten_verified_classifications
  from collections import Counter
  
  # Parse the classifications string
  try:
    classifications = ast.literal_eval(classifications_str)
  except:
    # Fallback if parsing fails
    return [species, 'all']
  
  # Flatten the classifications
  flattened = flatten_verified_classifications(species, classifications)
  
  # Calculate metrics
  n_different = len(set(flattened)) if flattened else 0
  n_wrong = sum(1 for c in flattened if c != species) if flattened else 0
  
  # Create divisions
  divisions = [
    species,
    f"{species}_n_different_{n_different}",
    f"{species}_n_wrong_{n_wrong}",
    'all'
  ]
  
  return divisions

def merge_metrics(metrics):
  aggregated = {
    'overall': metrics['all'],
    'by_species': {},
    'by_n_different': defaultdict(list),
    'by_n_wrong': defaultdict(list),
    'divisions': {}
  }

  aggregated['overall']['count'] = metrics['all'].get('total', 0)

  for key, values in metrics.items():
    if key == 'all': continue
    elif '_n_different_' in key:
      base_species, n = key.split('_n_different_')
      n = int(n)
      values_with_count = values.copy()
      values_with_count['count'] = values.get('total', 0)
      aggregated['by_n_different'][n].append(values_with_count)
      aggregated['divisions'][key] = values_with_count
    elif '_n_wrong_' in key:
      base_species, n = key.split('_n_wrong_')
      n = int(n)
      values_with_count = values.copy()
      values_with_count['count'] = values.get('total', 0)
      aggregated['by_n_wrong'][n].append(values_with_count)
      aggregated['divisions'][key] = values_with_count
    elif '_' not in key:
      values_with_count = values.copy()
      values_with_count['count'] = values.get('total', 0)
      aggregated['by_species'][key] = values_with_count
      aggregated['divisions'][key] = values_with_count,

  for category in ['by_n_different', 'by_n_wrong']:
    # First calculate counts
    count_by_n = {
      n: sum(v['count'] for v in values)
      for n, values in aggregated[category].items()
    }
    
    # Then calculate means for metrics
    aggregated[category] = {
      n: {
        metric: pd.DataFrame(values)[metric].mean()
        for metric in ['accuracy', 'precision', 'recall', 'f1']
        if not pd.DataFrame(values)[metric].isna().all()
      }
      for n, values in aggregated[category].items()
    }
    
    # Add counts back to the aggregated metrics
    for n in aggregated[category]:
      aggregated[category][n]['count'] = count_by_n[n]

  return aggregated

def eval_metrics_with_divisions(model, dataloader, df_lookup, idx_to_species, device):
  model.eval()

  stats = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0, "correct": 0, "total": 0})
  num_species = len(idx_to_species)
  confusion_matrix = torch.zeros(num_species, num_species)

  with torch.no_grad():
    sample_idx = 0  # Track position in df_lookup
    
    for batch_idx, (images, labels) in enumerate(dataloader):
      print(f"Batch {batch_idx+1}/{len(dataloader)}")
      images, labels = images.to(device), labels.to(device)
      outputs = model(images)
      _, predicted = torch.max(outputs.data, 1)

      for i in range(len(labels)):
        true_idx = labels[i].item()
        pred_idx = predicted[i].item()

        confusion_matrix[true_idx, pred_idx] += 1

        # Use idx_to_species mapping for both true and predicted species
        true_species = idx_to_species[true_idx]
        pred_species = idx_to_species[pred_idx]

        # Get the corresponding row from df_lookup
        if sample_idx < len(df_lookup):
          row = df_lookup.iloc[sample_idx]
          
          # Create all divisions using the Classifications data
          classifications_str = row.get('Classifications', '[]')
          true_divisions = create_species_divisions_from_classifications(true_species, classifications_str)
          pred_divisions = create_species_divisions_from_classifications(pred_species, classifications_str)
        else:
          # Fallback if we don't have row data
          true_divisions = [true_species, 'all']
          pred_divisions = [pred_species, 'all']

        # Update stats for all divisions
        for division in true_divisions:
          stats[division]["correct"] += int(pred_idx == true_idx)
          stats[division]["total"] += 1

          if true_idx == pred_idx:
            stats[division]["TP"] += 1
          else:
            # Handle FP for predicted divisions
            for pred_div in pred_divisions:
              if pred_div != 'all' and pred_div != division:
                stats[pred_div]["FP"] += 1
            # Handle FN for true division
            if division != 'all':
              stats[division]["FN"] += 1

        sample_idx += 1

  metrics = get_metrics(stats)
  aggregated_metrics = merge_metrics(metrics)
  
  return aggregated_metrics, confusion_matrix






def export_metrics(metrics, filename, species_order=["impala", "guineafowlvulturine", "zebraplains", "dikdik", "elephant", "zebragrevys", "baboon", "giraffe", "guineafowlhelmeted", "buffalo", "birdother", "hare", "hippo", "livestock", "vervetmonkey", "camel", "warthog"]):
    """
    Export metrics to a CSV file, optionally specifying species order.
    Args:
        metrics: metrics dict as returned by get_metrics
        filename: output CSV filename
        species_order: optional list of species names for row order
    """
    import pandas as pd

    # Extract overall accuracy if it exists
    overall_accuracy = None
    if 'all' in metrics and 'accuracy' in metrics['all']:
        overall_accuracy = metrics['all']['accuracy']

    # Create DataFrame excluding 'all' row
    species_metrics = {k: v for k, v in metrics.items() if k != 'all'}
    if not species_metrics:
        df = pd.DataFrame()
    else:
        # Determine order
        if species_order is not None:
            # Only include species present in metrics
            ordered_species = [s for s in species_order if s in species_metrics]
            # Add any missing species alphabetically at the end
            missing_species = sorted(set(species_metrics) - set(ordered_species))
            ordered_species += missing_species
        else:
            ordered_species = sorted(species_metrics.keys())
        sorted_species_metrics = {k: species_metrics[k] for k in ordered_species}
        df = pd.DataFrame.from_dict(sorted_species_metrics, orient='index')

    # Keep only the three main columns and format as percentages
    columns_to_keep = ['recall', 'precision', 'f1']
    available_columns = [col for col in columns_to_keep if col in df.columns]
    for col in available_columns:
        df[col] = df[col].map(lambda x: f'{x * 100:.1f}%' if pd.notnull(x) else '')
    if available_columns:
        df = df[available_columns]

    # Write to CSV
    df.to_csv(filename, index=True)

def export_normalized_confusion_matrix(confusion_matrix, idx_to_species, filename):
  """
  Export a row-normalized confusion matrix to CSV with animal labels on both axes.

  Args:
      confusion_matrix: square confusion matrix. Rows are true labels and
        columns are predicted labels. May be a torch.Tensor, numpy array, or
        other array-like object.
      idx_to_species: mapping or sequence where each index maps to an animal
        label in the same order as the confusion matrix.
      filename: output CSV filename.
  """
  import numpy as np

  if isinstance(confusion_matrix, torch.Tensor):
    matrix = confusion_matrix.detach().cpu().numpy()
  else:
    matrix = np.asarray(confusion_matrix)

  if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
    raise ValueError(f"confusion_matrix must be square, got shape {matrix.shape}")

  n_labels = matrix.shape[0]
  if isinstance(idx_to_species, dict):
    labels = [idx_to_species[i] for i in range(n_labels)]
  else:
    labels = list(idx_to_species)

  if len(labels) != n_labels:
    raise ValueError(
      f"idx_to_species has {len(labels)} labels but confusion_matrix is {n_labels}x{n_labels}"
    )

  parent_dir = os.path.dirname(filename)
  if parent_dir:
    os.makedirs(parent_dir, exist_ok=True)

  matrix = matrix.astype(float)
  row_sums = matrix.sum(axis=1)
  normalized_matrix = np.zeros_like(matrix)
  for i in range(n_labels):
    if row_sums[i] > 0:
      normalized_matrix[i] = matrix[i] / row_sums[i]

  df = pd.DataFrame(normalized_matrix, index=labels, columns=labels)
  df.to_csv(filename, index_label="true_label")

def average_confusion_matrix(confusion_matrices):
  """
  Average a list of confusion matrices element-wise.

  Args:
    confusion_matrices: list of confusion matrices. Each item may be a torch.Tensor or a numpy.ndarray.

  Returns:
    The element-wise average confusion matrix. If the first input is a torch.Tensor, returns a torch.Tensor on the same device
    (dtype=torch.float32) so downstream code that expects a Tensor works; otherwise returns a numpy.ndarray of dtype float.
  """
  import numpy as np
  import torch

  if not confusion_matrices:
    raise ValueError("confusion_matrices list is empty")

  first = confusion_matrices[0]
  first_is_tensor = isinstance(first, torch.Tensor)

  # Convert all to numpy arrays for safe averaging
  mats = []
  for m in confusion_matrices:
    if isinstance(m, torch.Tensor):
      mats.append(m.cpu().numpy())
    else:
      mats.append(np.asarray(m))

  # Ensure all shapes match
  shapes = {m.shape for m in mats}
  if len(shapes) != 1:
    raise ValueError(f"All confusion matrices must have the same shape, found shapes: {shapes}")

  stacked = np.stack(mats, axis=0).astype(float)
  avg = np.mean(stacked, axis=0)

  if first_is_tensor:
    # Preserve tensor type and put result on same device; use float dtype to keep fractional averages
    device = first.device if hasattr(first, 'device') else torch.device('cpu')
    return torch.tensor(avg, dtype=torch.float32, device=device)
  else:
    return avg
