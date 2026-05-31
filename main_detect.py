import matplotlib.pyplot as plt
from eval_utils import eval_metrics
import pandas as pd
import seaborn as sns
import numpy as np
import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights, vit_b_16, ViT_B_16_Weights
from pathlib import Path
import torch.nn as nn
from collections import defaultdict
import timm
import ast
from eval_utils import *
from AnimalDataset_detect import AnimalDataset
from generate_model_results import generate_model_results
from model_detect import load_model, get_transform, get_df, device, train, split
from heatmap import print_heatmap_normalized
from plot_accuracy_trends import  compare_models
import random
from PIL import ImageFile
from PIL import Image as Imagezz
ImageFile.LOAD_TRUNCATED_IMAGES = True
import json
import matplotlib.patches as patches

debug = False

def build_bbox_df(df, md_json_path, include_multidetect=False, conf_thresh=0.0):
    with open(md_json_path) as f:
        md = json.load(f)
    rows = []
    for img in md["images"]:
        subject_id = img["file"].replace(".jpg","")
        dets = [d for d in img["detections"] if d["conf"] >= conf_thresh]
        if len(dets) == 0:
            continue
        # keep only best detection
        if not include_multidetect:
            dets = [max(dets, key=lambda x: x["conf"])]
        for d in dets:
            x,y,w,h = d["bbox"]
            rows.append({
                "subject_id": subject_id,
                "bbox":[x, y, x+w, y+h]
            })
    det_df = pd.DataFrame(rows)
    df["subject_id"] = df["subject_id"].astype(str)
    det_df["subject_id"] = det_df["subject_id"].astype(str)
    df = df.merge(det_df, on="subject_id")
    return df

def visualize_full_image(dataset, idx):
    row = dataset.df.iloc[idx]
    img_path = dataset.img_dir / f"{row['subject_id']}.jpg"

    image = Imagezz.open(img_path).convert("RGB")
    W, H = image.size

    # apply ONLY metadata crop
    cl, ct, cr, cb = dataset.crop_left, dataset.crop_top, dataset.crop_right, dataset.crop_bottom
    image = image.crop((cl, ct, W - cr, H - cb))

    plt.imshow(image)
    plt.title(f"Full cropped image: {row['subject_id']}")
    plt.axis("off")
    plt.savefig(f"remove_metadata_{idx}.png")
    plt.show()    

def visualize_bbox(dataset, idx):
    row = dataset.df.iloc[idx]
    img_path = dataset.img_dir / f"{row['subject_id']}.jpg"

    image = Imagezz.open(img_path).convert("RGB")
    W, H = image.size

    cl, ct, cr, cb = dataset.crop_left, dataset.crop_top, dataset.crop_right, dataset.crop_bottom

    image = image.crop((cl, ct, W - cr, H - cb))
    new_W = W - cl - cr
    new_H = H - ct - cb

    x1, y1, x2, y2 = row["bbox"]

    x1 = x1 * W - cl
    x2 = x2 * W - cl
    y1 = y1 * H - ct
    y2 = y2 * H - ct
    x1 = max(0, min(new_W, x1))
    x2 = max(0, min(new_W, x2))
    y1 = max(0, min(new_H, y1))
    y2 = max(0, min(new_H, y2))

    fig, ax = plt.subplots(1)
    ax.imshow(image)

    rect = patches.Rectangle(
        (x1, y1),
        x2 - x1,
        y2 - y1,
        linewidth=2,
        edgecolor='red',
        facecolor='none'
    )
    ax.add_patch(rect)

    plt.title(f"BBox check: {row['subject_id']}")
    plt.axis("off")
    plt.savefig(f"bbox_{idx}.png")
    plt.show()    
    
def visualize_final(dataset, idx):
    image, label = dataset[idx]
    img = image.permute(1, 2, 0).numpy()
    img = (img * 0.5) + 0.5
    plt.imshow(img)
    plt.title(f"Final (resized): label={label}, shape={img.shape}")
    plt.axis("off")
    plt.savefig(f"final_{idx}.png")
    plt.show()    

def train_and_eval(model, trainloader, testloader, name, results_folder, epochs=10, lr=0.001, use_scheduler=False, validation_intervals=1, use_data_augmentation=True, continue_training=False, previous_epochs=0, balance_dataset_flag=True, step_size=5, gamma=0.5, loss_target=0, accuracy_target=1, idx_to_species=None, df_lookup=None, train_df_lookup=None, seed_offset=0):
  """
  Trains the model, evaluates on validation data, and saves metrics and heatmap images to results folder.
  Uses eval_metrics and get_metrics logic from eval_utils.py.
  """
  train(
    model, trainloader, epochs=epochs, name=name, loss_target=loss_target, accuracy_target=accuracy_target, training_accuracy_target=0.97, lr=lr,
    use_scheduler=use_scheduler, validation_loader=testloader, validation_intervals=validation_intervals,
    use_data_augmentation=use_data_augmentation, continue_training=continue_training, previous_epochs=previous_epochs,
    balance_dataset_flag=balance_dataset_flag, step_size=step_size, gamma=gamma, seed_offset=seed_offset
  )


  if train_df_lookup is not None:
      
      train_metrics, train_confusion_matrix = eval_metrics(model, trainloader, idx_to_species, device)
      results_dir = os.path.join(os.getcwd(), "17", "results", results_folder)
      os.makedirs(results_dir, exist_ok=True)
      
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
    
def xix(*args):
  return os.path.join(os.getcwd(), "19", *args)

def xvii(*args):
  return os.path.join(os.getcwd(), "17", *args)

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
    
    # the var dataset is used for training data. and it is looking at ac_consensus
    df, species_to_idx = get_df(xvii("dataframes",f"ac_consensus_{ground_truth}_balanced_700.csv"))
    transform = get_transform(width=240, height=240, crop_bottom=0, crop_left=0, crop_top=0)
    # ADDED CROP BACK
    
    df = build_bbox_df(df, xvii("dataframes","MegaDetector_PP.json"), include_multidetect=False)
    dataset = AnimalDataset(df, img_dir=xvii("ac_consensus"), transform=transform, crop_left=55, crop_top=35, crop_bottom=66)
    
    if debug:
        for _ in range(5):
            zi = random.randint(0, len(dataset)-1)
            visualize_full_image(dataset, zi)
            visualize_bbox(dataset, zi)
            visualize_final(dataset, zi)

    train_test_split_ratio = 1
    train_size = int(train_test_split_ratio * len(dataset))
    test_size = len(dataset) - train_size

    g_split = torch.Generator().manual_seed(5) # fixed
    g_dataloader = torch.Generator().manual_seed(5 + seed_offset) # varies
    train_indices, test_indices = split(dataset, train_test_split_ratio, generator=g_split)
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    for i in range(3):
        print(f"Sample {i}:")
        print(train_dataset[i])
    
    def worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed)
        random.seed(seed)

    trainloader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=4,
        worker_init_fn=worker_init_fn,
        persistent_workers=True,
        prefetch_factor=3,
        generator=g_dataloader
    )
    
    # testloader = DataLoader(test_dataset, batch_size=64, shuffle=True, num_workers=55, worker_init_fn=worker_init_fn, pin_memory=True, generator=g_dataloader, persistent_workers=True, prefetch_factor=10)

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
        name=f"seed{seed_offset}_p_{ground_truth}groundtruth_40e_lrs-0000005-5-07_boundingbox",
        results_folder=f"seed{seed_offset}_p_{ground_truth}groundtruth_lrs-0000005-5-07_boundingbox",
        epochs=40,
        lr=0.000005,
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
        seed_offset=seed_offset
    )

train_with_ground_truth("66", 0)

# df, species_to_idx = get_df(xvii("dataframes","ac_consensus_66_balanced_700.csv"))
# transform = get_transform(width=300, crop_bottom=66, crop_left=55, crop_top=35)
# idx_to_species = {idx: species for species, idx in species_to_idx.items()}

# vs_test_data = pd.read_csv(xvii("dataframes", "ac_verified_0j.csv"))
# vs_test_data["TrueSpecies"] = vs_test_data["TrueSpecies"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
# vs_test_data["species"] = vs_test_data["TrueSpecies"].apply(lambda x: x[0])
# vs_test_data["label"] = vs_test_data["TrueSpecies"].apply(lambda x: x[0]).map(species_to_idx)
# vs_test_data["Classifications"] = vs_test_data["Classifications"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)

# subset_size = int(len(vs_test_data) * 1 ) # can edit number to just take random fraction of expert verified dataset
# vs_test_data_subset = vs_test_data.sample(n=subset_size, random_state=42).reset_index(drop=True)
# print(f"Using subset: {len(vs_test_data_subset)} samples out of {len(vs_test_data)}")

# vs_test_dataset = AnimalDataset(vs_test_data_subset, img_dir=xvii("ac_verified"), transform=transform)
# vs_testloader = DataLoader(vs_test_dataset, batch_size=64, shuffle=True, pin_memory=True, num_workers=30, persistent_workers=True, prefetch_factor=4)

# metrics = eval_volunteer_metrics(vs_test_data)

# # Create a non-shuffled loader for predictions to maintain index alignment
# vs_testloader_no_shuffle = DataLoader(vs_test_dataset, batch_size=64, shuffle=False, pin_memory=True, num_workers=25, persistent_workers=True, prefetch_factor=4)



# model_66gt_p_0 = load_model(xvii("models", "seed0_p_66groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-21e.pth"), species_to_idx)
# model_66gt_p_1 = load_model(xvii("models", "seed1_p_66groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-21e.pth"), species_to_idx)
# model_66gt_p_2 = load_model(xvii("models", "seed2_p_66groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-21e.pth"), species_to_idx)

# model_90gt_p_0 = load_model(xvii("models", "seed0_p_90groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-16e.pth"), species_to_idx)
# model_90gt_p_1 = load_model(xvii("models", "seed1_p_90groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-17e.pth"), species_to_idx)
# model_90gt_p_2 = load_model(xvii("models", "seed2_p_90groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_tr-acc-reached-18e.pth"), species_to_idx)

# model_66gt_r_p_0 = load_model(xvii("models", "seed0_p_66groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_random_tr-acc-reached-34e.pth"), species_to_idx)
# model_66gt_r_p_1 = load_model(xvii("models", "seed1_p_66groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_random_tr-acc-reached-35e.pth"), species_to_idx)
# model_66gt_r_p_2 = load_model(xvii("models", "seed2_p_66groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_random_tr-acc-reached-33e.pth"), species_to_idx)

# model_90gt_r_p_0 = load_model(xvii("models", "seed0_p_90groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_random_tr-acc-reached-23e.pth"), species_to_idx)
# model_90gt_r_p_1 = load_model(xvii("models", "seed1_p_90groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_random_tr-acc-reached-26e.pth"), species_to_idx)
# model_90gt_r_p_2 = load_model(xvii("models", "seed2_p_90groundtruth_80e_lrs-0002-5-07_augmented-nc_w300_rn50_rta_random_tr-acc-reached-22e.pth"), species_to_idx)

# results_90gt_p_0 = generate_model_results(model_90gt_p_0, vs_testloader_no_shuffle, vs_test_dataset)
# results_90gt_p_1 = generate_model_results(model_90gt_p_1, vs_testloader_no_shuffle, vs_test_dataset)
# results_90gt_p_2 = generate_model_results(model_90gt_p_2, vs_testloader_no_shuffle, vs_test_dataset)

# # Create the entropy analysis plot
# print("Creating entropy vs accuracy plot...")
# compare_models([([results_66gt_0, results_66gt_1, results_66gt_2], "66% ground truth"), ([results_90gt_0, results_90gt_1, results_90gt_2], "90% ground truth"),([results_100gt_0, results_100gt_1, results_100gt_2], "100% ground truth")], entropy_results_pretrained_list=[[results_66gt_p_0, results_66gt_p_1, results_66gt_p_2], [results_90gt_p_0, results_90gt_p_1, results_90gt_p_2], [results_100gt_p_0, results_100gt_p_1, results_100gt_p_2]], upper_buffer=0.00058, save_path=xvii("3seeds_66vs90vs100.png"))
# compare_models([([results_90gt_r_0, results_90gt_r_1, results_90gt_r_2], "90% random"),([results_90gt_0, results_90gt_1, results_90gt_2], "90% majority vote")], upper_buffer=0.00058, save_path=xvii("random_vs_majority.pdf"))

# compare_models([([results_100gt_0, results_100gt_1, results_100gt_2], "100% ResNet-50"),([results_100gt_rn18_0, results_100gt_rn18_1, results_100gt_rn18_2], "100% ResNet-18")], upper_buffer=0.0003, save_path=xvii("rn50_vs_rn18.png"))

# compare_models([([results_66gt_p_0, results_66gt_p_1, results_66gt_p_2], "66% ground truth"),([results_90gt_p_0, results_90gt_p_1, results_90gt_p_2], "90% ground truth")], entropy_results_pretrained_list=[[results_66gt_r_p_0, results_66gt_r_p_1, results_66gt_r_p_2],[results_90gt_r_p_0, results_90gt_r_p_1, results_90gt_r_p_2]], upper_buffer=0.00058, save_path=xvii("random_vs_majority_pretrained.png"))
