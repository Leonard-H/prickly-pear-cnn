import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np  
  
def print_heatmap_normalized(confusion_matrix, idx_to_species, heatmap_path, species_labels=[
    "Baboon", "Bird (other)", "Buffalo", "Camel", "Dikdik", "Elephant", "Giraffe",
    "Helmeted Guineafowl", "Vulturine Guineafowl", "Hare", "Hippo", "Impala", "Livestock",
    "Vervet Monkey", "Warthog", "Grévy's Zebra", "Plains Zebra"
]):
  """
  Used for visual analysis of the confusion matrix, reordered by frequency of true labels.

  Args:
    confusion_matrix: square matrix (torch.Tensor or numpy array) of counts (true x predicted)
    idx_to_species: iterable mapping index -> species key used to compute default labels
    heatmap_path: path to save the heatmap image
    species_labels: optional list of pretty labels (strings) to display on axes in the same order as idx_to_species
  """
  import torch
  import numpy as _np
  import matplotlib.pyplot as plt
  import seaborn as sns

  # Convert to numpy array for consistent handling
  if isinstance(confusion_matrix, torch.Tensor):
    cm_numpy = confusion_matrix.detach().cpu().numpy()
  else:
    cm_numpy = _np.asarray(confusion_matrix)

  cm_float = cm_numpy.astype(float)
  n = cm_float.shape[0]

  # --- Reorder by frequency (row sums descending) ---
  row_sums = cm_float.sum(axis=1)
  order = _np.argsort(-row_sums)  # descending order
  cm_reordered = cm_float[order][:, order]

  # Normalize row-wise
  cm_normalized = _np.zeros_like(cm_reordered)
  row_sums_reordered = cm_reordered.sum(axis=1)
  for i in range(n):
    if row_sums_reordered[i] > 0:
      cm_normalized[i] = cm_reordered[i] / row_sums_reordered[i]

  # Labels reordered accordingly
  if species_labels is not None:
    if len(species_labels) != n:
      raise ValueError(f"species_labels length {len(species_labels)} does not match confusion matrix size {n}")
    labels = [species_labels[i] for i in order]
  else:
    labels = [idx_to_species[i] for i in order]

  # Create figure
  plt.figure(figsize=(max(12, n * 0.8), max(10, n * 0.6)))

  ax = sns.heatmap(
      cm_normalized,
      annot=True,
      fmt='.2f',
      cmap='Blues',
      xticklabels=labels,
      yticklabels=labels,
      vmin=0,
      vmax=1,
      annot_kws={'size': 9},
      cbar_kws={'shrink': 0.6}
  )

  # Tick label sizes
  ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right', fontsize=15)
  ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=15)

  # Axis labels and title
  ax.set_xlabel('Predicted', labelpad=20, fontsize=22)
  ax.set_ylabel('True', labelpad=20, fontsize=22)
  ax.set_title('Confusion Matrix of Classifications', pad=20, fontsize=24)

  # Colorbar
  cbar = ax.collections[0].colorbar
  cbar.ax.tick_params(labelsize=16)
  cbar.ax.yaxis.label.set_size(25)
  cbar.set_label('Proportion (per-row)', size=18)

  plt.tight_layout()
  plt.savefig(heatmap_path, bbox_inches='tight', dpi=300, pad_inches=0.05)
  plt.close()


def print_species_accuracy_heatmap(metrics_list, model_names, save_path=None, species_order=["all", "impala", "guineafowlvulturine", "zebraplains", "dikdik", "elephant", "zebragrevys", "baboon", "giraffe", "guineafowlhelmeted", "buffalo", "birdother", "hare", "hippo", "livestock", "vervetmonkey", "camel", "warthog"]):
    """
    Plots a heatmap of accuracy (recall) for each species and each model.
    Args:
        metrics_list: List of metrics dicts (from get_metrics/eval_metrics).
        model_names: List of strings, one per model.
        save_path: Optional path to save the figure.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Collect all species reported by any metrics dict
    all_species = set()
    for metrics in metrics_list:
        all_species.update(metrics.keys())

    # Respect the provided species ordering (keep requested species even if missing)
    if species_order is not None:
        species_list = []
        seen = set()
        for species in species_order:
            if species not in seen:
                species_list.append(species)
                seen.add(species)

        missing_from_metrics = [s for s in species_list if s not in all_species]
        if missing_from_metrics:
            print(f"[print_species_accuracy_heatmap] Warning: requested order includes species with no metrics: {missing_from_metrics}")

        # Append any remaining species (those not explicitly ordered) in a stable alphabetical order
        remaining_species = sorted(all_species - seen)
        species_list.extend(remaining_species)
    else:
        species_list = sorted(all_species)

    # Prepare data matrix (only recall → accuracy)
    data = []
    for species in species_list:
        row = []
        for metrics in metrics_list:
            m = metrics.get(species, {})
            row.append(m.get("recall", np.nan)) if species != "all" else row.append(m.get("accuracy", np.nan))  # recall shown as accuracy
        data.append(row)
    data = np.array(data)
    
    print(data)

    # Column labels = model names
    col_labels = model_names

    # Plot with linear scale (0.5–1.0 range)
    plt.figure(figsize=(0.8 * len(model_names) * 3, 1.2 * len(species_list)))
    ax = sns.heatmap(
        data, annot=False, fmt=".2f", cmap="YlGnBu",
        yticklabels=species_list, xticklabels=col_labels,
        vmin=0.6, vmax=1.0, cbar_kws={'label': 'Accuracy'}
    )
    cbar = ax.collections[0].colorbar
    cbar.ax.set_ylabel('Test Accuracy', fontsize=35)
    cbar.ax.tick_params(labelsize=30)  

    # Labels
    
    print(species_list)
    ax.set_ylabel("Species", fontsize=25, labelpad=20)
    ax.set_yticklabels(species_list, rotation=0, fontsize=18)
    ax.set_xlabel("Accuracy of Models", fontsize=35, labelpad=20, y=2)
    ax.set_xticklabels(col_labels, rotation=0, ha='center', fontsize=27)
    
    ax.set_yticks([]) 
    ax.set_yticklabels([])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300, pad_inches=0.1)
    plt.show()
