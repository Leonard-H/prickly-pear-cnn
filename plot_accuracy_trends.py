import ast
import matplotlib.pyplot as plt
from collections import Counter
from scipy.stats import entropy
import numpy as np
import pandas as pd
from scipy import stats
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator
  
def flatten_verified_classifications(species, classifications):
  """
  Flatten a 2D array of classifications to a 1D array.
  
  Args:
    species: The true species for this image
    classifications: 2D array where each sub-array contains species identified by a volunteer
    
  Returns:
    1D array of strings, same length as classifications
  """
  import random
  from collections import Counter
  
  single_species = []
  for classification in classifications:
    if len(classification) == 1: single_species.append(classification[0])
  
  if single_species: most_common = Counter(single_species).most_common(1)[0][0]
  else: most_common = None
  
  result = []
  
  for classification in classifications:     
    if len(classification) == 1 and classification[0] != "blank":
      result.append(classification[0])
    elif len(classification) > 1:
      if species in classification: result.append(species)
      elif most_common and most_common in classification: result.append(most_common)
      else: result.append(random.choice(classification))
    else:
      result.append(None)
  
  return result

# def get_shannon_entropy(subject, normalize_entropy=False):
#   """Return Shannon entropy (bits) of volunteer votes, optionally normalized."""
#   flattened_classifications = flatten_verified_classifications(
#     subject["TrueSpecies"][0], subject["Classifications"]
#   )

#   filtered_votes = [c for c in flattened_classifications if c is not None]
#   if not filtered_votes:
#     return 0.0

#   counts = Counter(filtered_votes)
#   total_votes = sum(counts.values())
#   if total_votes == 0:
#     return 0.0

#   probabilities = np.array(list(counts.values()), dtype=float) / total_votes
#   raw_entropy = entropy(probabilities, base=2)

#   if not normalize_entropy: return float(raw_entropy)

#   support = len(counts)
#   if support <= 1: return 0.0

#   return float(raw_entropy / np.log2(support))


def get_shannon_entropy(subject):
  flattened_classifications = flatten_verified_classifications(subject["TrueSpecies"][0], subject["Classifications"])
  counts = Counter(flattened_classifications)
  probabilities = np.array(list(counts.values())) / len(flattened_classifications)
  return entropy(probabilities, base=2)




def plot_entropy_vs_accuracy(entropy_results, bin_method='equal_width', n_bins=5, upper_buffer=0):
  """
  Plot model accuracy vs Shannon entropy of volunteer classifications.
  
  Args:
    entropy_results: List of tuples (entropy, correct) from generate_model_results
    bin_method: 'equal_width', 'equal_freq', or 'custom'
    n_bins: Number of bins to use
  """
  
  # Extract entropies and accuracies from tuples
  entropies = np.array([result[0] for result in entropy_results])
  accuracies = np.array([result[1] for result in entropy_results])
  
  # Logistic regression: test if entropy predicts accuracy (binary outcome)
  try:
    import statsmodels.api as sm
    X_logit = sm.add_constant(entropies)
    model_logit = sm.Logit(accuracies, X_logit)
    result_logit = model_logit.fit(disp=0)
    coef = result_logit.params[1]
    pval = result_logit.pvalues[1]
    odds_ratio = np.exp(coef)
    print(f"\nLogistic regression: logit(accuracy) = {result_logit.params[0]:.4f} + {coef:.4f} * entropy")
    print(f"Logistic regression p-value for entropy: {pval:.6f}")
    print(f"Odds ratio for entropy: {odds_ratio:.4f}")
    if pval < 0.001:
      print("*** Highly significant (p < 0.001)")
    elif pval < 0.01:
      print("** Significant (p < 0.01)")
    elif pval < 0.05:
      print("* Significant (p < 0.05)")
    else:
      print("Not significant (p >= 0.05)")
  except ImportError:
    print("statsmodels is not installed. Install it with 'pip install statsmodels' to run logistic regression.")
  except Exception as e:
    print(f"Logistic regression failed: {e}")

  # For bins analysis, optionally exclude top upper_buffer fraction of subjects by entropy
  if upper_buffer > 0:
    cutoff = np.quantile(entropies, 1 - upper_buffer)
    bin_mask = entropies <= cutoff
    entropies_bins = entropies[bin_mask]
    accuracies_bins = accuracies[bin_mask]
  else:
    entropies_bins = entropies
    accuracies_bins = accuracies
  
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
  
  # Plot 1: Scatter plot with linear regression line
  ax1.scatter(entropies, accuracies, alpha=0.6, s=30)
  
  # Add linear regression line
  slope, intercept, r_value, p_value, std_err = stats.linregress(entropies, accuracies)
  line_x = np.array([entropies.min(), entropies.max()])
  line_y = slope * line_x + intercept
  
  ax1.plot(line_x, line_y, 'r-', linewidth=2, label=f'r={r_value:.3f}, p={p_value:.3f}')
  ax1.set_xlabel('Shannon Entropy')
  ax1.set_ylabel('Model Accuracy (0/1)')
  ax1.set_title('Model Accuracy vs Shannon Entropy (Scatter)')
  ax1.grid(True, alpha=0.3)
  ax1.legend()
  
  # Plot 2: Binned analysis (optionally filtered by entropy_ceiling)
  if bin_method == 'equal_width':
    bins = np.linspace(entropies_bins.min(), entropies_bins.max(), n_bins + 1)
  elif bin_method == 'equal_freq':
    bins = np.percentile(entropies_bins, np.linspace(0, 100, n_bins + 1))
  else:  # custom bins
    bins = np.linspace(0, entropies_bins.max(), n_bins + 1)

  bin_centers = []
  bin_accuracies = []
  bin_counts = []
  bin_stds = []
  bin_labels = []  # Store labels for bins that actually have data

  for i in range(len(bins) - 1):
    mask = (entropies_bins >= bins[i]) & (entropies_bins < bins[i + 1])
    if i == len(bins) - 2:  # Include the last point
      mask = (entropies_bins >= bins[i]) & (entropies_bins <= bins[i + 1])

    if np.sum(mask) > 0:
      bin_centers.append((bins[i] + bins[i + 1]) / 2)
      bin_acc = accuracies_bins[mask]
      bin_accuracies.append(np.mean(bin_acc))
      bin_counts.append(len(bin_acc))
      bin_stds.append(np.std(bin_acc) / np.sqrt(len(bin_acc)))  # Standard error
      bin_labels.append(f'{bins[i]:.2f}-{bins[i+1]:.2f}')  # Only add label for bins with data

  ax2_twin = ax2.twinx()

  # Plot sample size as faded bars (background)
  bars = ax2_twin.bar(
      range(len(bin_centers)), bin_counts,
      width=0.7, alpha=0.25, color='gray', label='Sample Size', zorder=1)
  ax2_twin.set_ylabel('Sample Count')

  # Plot accuracy as a line with dots and error bars (standard error)
  line = ax2.errorbar(
      range(len(bin_centers)), bin_accuracies, yerr=bin_stds,
      fmt='o-', color='C0', capsize=5, label='Mean Accuracy', zorder=2)
  ax2.set_xlabel('Entropy Bins')
  ax2.set_ylabel('Mean Model Accuracy')
  ax2.set_title('Model Accuracy by Entropy Bins')
  ax2.grid(True, alpha=0.3)

  # Set x-tick labels for bins that actually have data
  ax2.set_xticks(range(len(bin_centers)))
  ax2.set_xticklabels(bin_labels, rotation=45, ha='right')

  # Combine both handles for a single legend in the top right
  handles = [line, bars]
  labels = ['Mean Accuracy', 'Sample Size']
  ax2.legend(handles, labels, loc='upper right')
  
  
  plt.tight_layout()
  plt.savefig('entropy_vs_accuracy.png', dpi=300, bbox_inches='tight')
  plt.show()
  
  # Print summary statistics
  print("\nEntropy vs Accuracy Analysis:")
  print(f"Entropy range: {entropies.min():.3f} - {entropies.max():.3f}")
  print(f"Overall accuracy: {np.mean(accuracies):.3f}")
  
  # Linear regression statistics
  print(f"Linear regression: y = {slope:.4f}x + {intercept:.4f}")
  print(f"Correlation coefficient (r): {r_value:.3f}")
  print(f"R-squared: {r_value**2:.3f}")
  print(f"P-value: {p_value:.6f}")
  if p_value < 0.001:
    print("*** Highly significant (p < 0.001)")
  elif p_value < 0.01:
    print("** Significant (p < 0.01)")
  elif p_value < 0.05:
    print("* Significant (p < 0.05)")
  else:
    print("Not significant (p >= 0.05)")
  
  return {
    'entropies': entropies,
    'accuracies': accuracies,
    'correlation': r_value,
    'r_squared': r_value**2,
    'p_value': p_value,
    'slope': slope,
    'intercept': intercept
  }
  
  


def plot_entropy_scatter_simple(entropy_results):
  """
  Simple scatter plot using entropy results tuples.
  
  Args:
    entropy_results: List of tuples (entropy, correct) from generate_model_results
  """
  # Extract entropies and accuracies from tuples
  entropies = np.array([result[0] for result in entropy_results])
  accuracies = np.array([result[1] for result in entropy_results])
  
  # Create single plot
  fig, ax = plt.subplots(1, 1, figsize=(8, 6))
  
  # Scatter plot
  ax.scatter(entropies, accuracies, alpha=0.6, s=30)
  
  # Add linear regression line
  slope, intercept, r_value, p_value, std_err = stats.linregress(entropies, accuracies)
  
  # Create line points
  line_x = np.array([entropies.min(), entropies.max()])
  line_y = slope * line_x + intercept
  
  ax.plot(line_x, line_y, 'r-', linewidth=2, label=f'Linear fit (R²={r_value**2:.3f})')
  ax.set_xlabel('Shannon Entropy')
  ax.set_ylabel('Model Accuracy (0/1)')
  ax.set_title('Model Accuracy vs Shannon Entropy')
  ax.grid(True, alpha=0.3)
  ax.legend()
  
  plt.tight_layout()
  plt.savefig('entropy_scatter_simple.png', dpi=300, bbox_inches='tight')
  plt.show()
  
  # Print summary statistics
  print("\nEntropy vs Accuracy Analysis:")
  print(f"Entropy range: {entropies.min():.3f} - {entropies.max():.3f}")
  print(f"Overall accuracy: {np.mean(accuracies):.3f}")
  
  # Linear regression statistics
  print(f"Linear regression: y = {slope:.4f}x + {intercept:.4f}")
  print(f"Correlation coefficient (r): {r_value:.3f}")
  print(f"R-squared: {r_value**2:.3f}")
  print(f"P-value: {p_value:.6f}")
  if p_value < 0.001:
    print("*** Highly significant (p < 0.001)")
  elif p_value < 0.01:
    print("** Significant (p < 0.01)")
  elif p_value < 0.05:
    print("* Significant (p < 0.05)")
  else:
    print("Not significant (p >= 0.05)")
  
  return {
    'entropies': entropies,
    'accuracies': accuracies,
    'correlation': r_value,
    'r_squared': r_value**2,
    'p_value': p_value,
    'slope': slope,
    'intercept': intercept
  }
  
  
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
    entropy_results_pretrained_list: Optional list of pretrained results arranged as an array of arrays.
      - If provided, must be the same structure/ordering as entropy_results_list: one entry per model label, where each entry
        is a list/array of entropy_results arrays (different seeds/runs) or a single array. Each will be merged across seeds
        and binned the same way as the non-pretrained results. Pretrained points are plotted to the right and as outlined markers.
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
  yellow = colors.pop(1)
  # red = colors.pop(3)
  # colors = [red] + colors 
  
  print(colors)
  
  markers = [
    # 'v', 
    'o', 
    # 's', 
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

    # Plot non-pretrained (filled markers)
    line = ax.errorbar(
      x_positions, bin_accuracies, yerr=bin_stds,
      fmt=markers[(idx+colour_symbol_offset) % len(markers)], color=colors[(idx+colour_symbol_offset) % len(colors)], capsize=5, label=model_label, zorder=2, markersize=8)
    handles.append(line)
    labels.append(model_label)

    # If pretrained results provided for this same model index, plot them outlined to the right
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

        # X positions for pretrained: shift to the right
        x_positions_pre = x_base + offset
        # Plot pretrained as outlined markers (no facecolor)
        from matplotlib.lines import Line2D
        pre_line = ax.errorbar(
          x_positions_pre, pre_bin_accuracies, yerr=pre_bin_stds,
          fmt=markers[(idx+colour_symbol_offset) % len(markers)], color=colors[(idx+colour_symbol_offset) % len(colors)], capsize=5,
          markeredgecolor=colors[(idx+colour_symbol_offset) % len(colors)], markerfacecolor='none', label=None, zorder=3, markersize=8)
        # Do not add separate label entries for pretrained per-model; we'll append a legend note below

  ax.set_xlabel('Entropy Bins', fontsize=20)
  ax.set_ylabel('Model Accuracy on Test Set', fontsize=20)
  ax.set_ylim(top=1.0)
  ax.grid(True, alpha=0.3)
  ax.tick_params(labelsize=14)
  ax.set_xticks(range(len(bin_centers)), fontsize=14)
  ax.set_xticklabels(bin_labels, rotation=0, ha='center', fontsize=14)

  # Build legend: one entry per model (from non-pretrained lines) + a note about pretrained outline style
  # Extract the first artist from each errorbar container for legend handles
  legend_handles = [h[0] if isinstance(h, tuple) or hasattr(h, '__iter__') else h for h in handles]
  legend_labels = labels

  # If pretrained results provided, append two grouped legend entries at the bottom:
  # 1) filled markers -> pretrained on 100% serengeti
  # 2) outlined markers -> pretrained on 66% serengeti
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
    combined_labels = legend_labels + ["not pretrained", "pretrained"]

    handler_map = {tuple: HandlerTuple(ndivide=None)}
  else:
    combined_handles = legend_handles
    combined_labels = legend_labels
    handler_map = None

  ax.legend(combined_handles, combined_labels, loc='upper right', fontsize=14, handler_map=handler_map)

  plt.tight_layout()
  plt.savefig(save_path, dpi=300, bbox_inches='tight')
  
  
  
def compare_models_n_wrong_different(wrong_different_results_list, wrong_max=0, different_max=0, save_path='compare_models_wrong_different.pdf', pretrained_wrong_different_list=None):
  """
  Compare multiple models using accuracy vs n_wrong and n_different analysis.
  Args:
    wrong_different_results_list: List of tuples (results, label)
      - results: List of tuples (n_wrong, n_different, correct) for one model or a list of such arrays (multiple runs)
      - label: String label for the model
    wrong_max: cap for n_wrong axis (0 means no cap)
    different_max: cap for n_different axis (0 means no cap)
    save_path: file to save plot
    pretrained_wrong_different_list: Optional list parallel to wrong_different_results_list providing pretrained runs.
      Each entry should match the structure of the corresponding entry in wrong_different_results_list (single array or list of arrays).
      If provided, pretrained points are plotted outlined and shifted to the right; non-pretrained are shifted to the left.
  """
  import numpy as np
  import matplotlib.pyplot as plt
  colors = plt.cm.tab10.colors
  markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']

  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

  # Use only the first list in the first model's results for sample size bars
  first_results = wrong_different_results_list[0][0]
  if isinstance(first_results, list) and len(first_results) > 0 and isinstance(first_results[0], (list, tuple)):
      sample_list = first_results[0]
  else:
      sample_list = list(first_results)

  n_wrong_first = np.array([r[0] for r in sample_list])
  n_different_first = np.array([r[1] for r in sample_list])

  wrong_x = sorted(set(n_wrong_first))
  if wrong_max > 0:
      wrong_x = [x for x in wrong_x if x <= wrong_max]
  wrong_samples = [np.sum(n_wrong_first == i) for i in wrong_x]

  diff_x = sorted(set(n_different_first))
  if different_max > 0:
      diff_x = [x for x in diff_x if x <= different_max]
  diff_samples = [np.sum(n_different_first == i) for i in diff_x]

  # Plot sample size bars (background) once for each axis
  ax1_twin = ax1.twinx()
  bars1 = ax1_twin.bar(wrong_x, wrong_samples, width=0.6, alpha=0.3, color='gray', zorder=1)
  ax1_twin.set_ylabel('Sample Size', fontsize=20)
  max_wrong = max(wrong_samples) if wrong_samples else 100
  ax1_twin.set_ylim(0, max_wrong * 1.2)

  ax2_twin = ax2.twinx()
  bars2 = ax2_twin.bar(diff_x, diff_samples, width=0.6, alpha=0.3, color='gray', zorder=1)
  ax2_twin.set_ylabel('Sample Size', fontsize=20)
  max_diff = max(diff_samples) if diff_samples else 100
  ax2_twin.set_ylim(0, max_diff * 1.2)

  # Helper to merge inputs that might be list-of-arrays or single array
  def _merge_input(results):
    if isinstance(results, list) and len(results) > 0 and isinstance(results[0], (list, tuple)):
      merged = []
      for arr in results:
        merged.extend(arr)
    else:
      merged = list(results)
    return merged

  # x positions base (use the actual category values so bars align)
  x_base_wrong = np.array(wrong_x, dtype=float)
  x_base_diff = np.array(diff_x, dtype=float)
  offset = 0.18  # shift left/right for non-pretrained vs pretrained

  # Store legend handles/labels for filled markers (non-pretrained)
  legend_handles = []
  legend_labels = []

  # Iterate over models
  for idx, (results, label) in enumerate(wrong_different_results_list):
      # merge potential list-of-arrays
      merged = _merge_input(results)

      n_wrong = np.array([r[0] for r in merged]) if len(merged) > 0 else np.array([])
      n_different = np.array([r[1] for r in merged]) if len(merged) > 0 else np.array([])
      correct = np.array([r[2] for r in merged]) if len(merged) > 0 else np.array([])

      # --- Plot 1: Accuracy vs n_wrong ---
      means_wrong = []
      errs_wrong = []
      for x in wrong_x:
        vals = correct[n_wrong == x]
        if len(vals) > 0:
          means_wrong.append(np.mean(vals))
          errs_wrong.append(np.std(vals) / np.sqrt(len(vals)))
        else:
          means_wrong.append(np.nan)
          errs_wrong.append(np.nan)

      # X positions for this model (non-pretrained -> left)
      x_pos_wrong = x_base_wrong - offset if pretrained_wrong_different_list is not None else x_base_wrong

      # Plot non-pretrained as markers with error bars (no connecting line)
      color = colors[idx % len(colors)]
      marker = markers[idx % len(markers)]
      h1 = ax1.errorbar(x_pos_wrong, means_wrong, yerr=errs_wrong,
                        fmt=marker, color=color, ecolor=color, capsize=5,
                        linestyle='None', markerfacecolor=color, markeredgecolor=color, markersize=8, zorder=3)

      # Save legend handle & label for filled markers
      legend_handles.append(h1[0])
      legend_labels.append(label)

      # If pretrained data provided for this model, plot outlined markers to the right
      if pretrained_wrong_different_list is not None:
        try:
          pre_entry = pretrained_wrong_different_list[idx]
        except Exception:
          pre_entry = None

        if pre_entry is not None:
          merged_pre = _merge_input(pre_entry)
          n_wrong_pre = np.array([r[0] for r in merged_pre]) if len(merged_pre) > 0 else np.array([])
          correct_pre = np.array([r[2] for r in merged_pre]) if len(merged_pre) > 0 else np.array([])

          means_wrong_pre = []
          errs_wrong_pre = []
          for x in wrong_x:
            vals = correct_pre[n_wrong_pre == x]
            if len(vals) > 0:
              means_wrong_pre.append(np.mean(vals))
              errs_wrong_pre.append(np.std(vals) / np.sqrt(len(vals)))
            else:
              means_wrong_pre.append(np.nan)
              errs_wrong_pre.append(np.nan)

          x_pos_wrong_pre = x_base_wrong + offset
          # outlined markers: no facecolor
          ax1.errorbar(x_pos_wrong_pre, means_wrong_pre, yerr=errs_wrong_pre,
                       fmt=marker, color=color, ecolor=color, capsize=5,
                       linestyle='None', markerfacecolor='none', markeredgecolor=color, markersize=8, zorder=4)

      # --- Plot 2: Accuracy vs n_different ---
      means_diff = []
      errs_diff = []
      for x in diff_x:
        vals = correct[n_different == x]
        if len(vals) > 0:
          means_diff.append(np.mean(vals))
          errs_diff.append(np.std(vals) / np.sqrt(len(vals)))
        else:
          means_diff.append(np.nan)
          errs_diff.append(np.nan)

      x_pos_diff = x_base_diff - offset if pretrained_wrong_different_list is not None else x_base_diff

      h2 = ax2.errorbar(x_pos_diff, means_diff, yerr=errs_diff,
                        fmt=marker, color=color, ecolor=color, capsize=5,
                        linestyle='None', markerfacecolor=color, markeredgecolor=color, markersize=8, zorder=3)

      # If pretrained provided, plot outlined for diff
      if pretrained_wrong_different_list is not None and pre_entry is not None:
        means_diff_pre = []
        errs_diff_pre = []
        n_diff_pre = np.array([r[1] for r in merged_pre]) if len(merged_pre) > 0 else np.array([])
        correct_pre = np.array([r[2] for r in merged_pre]) if len(merged_pre) > 0 else np.array([])
        for x in diff_x:
          vals = correct_pre[n_diff_pre == x]
          if len(vals) > 0:
            means_diff_pre.append(np.mean(vals))
            errs_diff_pre.append(np.std(vals) / np.sqrt(len(vals)))
          else:
            means_diff_pre.append(np.nan)
            errs_diff_pre.append(np.nan)

        x_pos_diff_pre = x_base_diff + offset
        ax2.errorbar(x_pos_diff_pre, means_diff_pre, yerr=errs_diff_pre,
                     fmt=marker, color=color, ecolor=color, capsize=5,
                     linestyle='None', markerfacecolor='none', markeredgecolor=color, markersize=8, zorder=4)

  # Axis labels and formatting
  ax1.set_xlabel('Number of Volunteer Misclassifications', fontsize=20)
  ax1.set_ylabel('Accuracy', fontsize=20)
  ax1.grid(True, alpha=0.3)
  ax1.set_ylim(0, 1)

  ax2.set_xlabel('Volunteer Classification Diversity', fontsize=20)
  ax2.set_ylabel('Test Accuracy', fontsize=20)
  ax2.grid(True, alpha=0.3)
  ax2.set_ylim(0, 1)
  ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

  # Ensure tick label sizes match compare_models
  ax1.tick_params(labelsize=14)
  ax1_twin.tick_params(labelsize=14)
  ax2.tick_params(labelsize=14)
  ax2_twin.tick_params(labelsize=14)

  # Make twin y-axis label sizes match compare_models
  ax1_twin.set_ylabel('Sample Size', fontsize=20)
  ax2_twin.set_ylabel('Sample Size', fontsize=20)

  if pretrained_wrong_different_list is not None:
    outline_handles = []
    for i in range(len(legend_labels)):
        m = markers[i % len(markers)]
        c = colors[i % len(colors)]
        outline_handles.append(
            plt.Line2D([0], [0],
                       marker=m, color=c,
                       markerfacecolor='none',
                       markeredgecolor=c,
                       markersize=8,
                       linestyle='')
        )

    pretrained_handle = tuple(outline_handles)

    combined_handles = legend_handles + [pretrained_handle]
    combined_labels = legend_labels + ["pretrained"]

    handler_map = {tuple: HandlerTuple(ndivide=None)}

  else:
      combined_handles = legend_handles
      combined_labels = legend_labels
      handler_map = None

  ax1.legend(combined_handles, combined_labels,
            bbox_to_anchor=(1, 0.4), fontsize=14,
            handler_map=handler_map)

  ax1.set_ylim(0.52, 1)
  ax2.set_ylim(0.52, 1)
  ax1_twin.set_ylim(0, 7000)
  ax2_twin.set_ylim(0, 7000)

  # ax2.legend(combined_handles, combined_labels,
  #           loc='upper right', fontsize=14,
  #           handler_map=handler_map)
  
  plt.tight_layout()
  plt.savefig(save_path, dpi=300, bbox_inches='tight')
