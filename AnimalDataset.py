from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import pandas as pd
import os

class AnimalDataset(Dataset):
  def __init__(self, df, img_dir, transform=None):
    self.df = df
    self.img_dir = Path(img_dir)
    self.transform = transform

  def __len__(self):
    return len(self.df)

  def __getitem__(self,idx):
    row = self.df.iloc[idx]
    img_path = self.img_dir / (str(row["subject_id"]) + ".jpg")
    image = Image.open(img_path).convert("RGB")
    label = row["label"]
    if self.transform: image = self.transform(image)
    return image, label
  
class SerengetiAnimalDataset(Dataset):
  def __init__(self, df, img_dir, transform=None):
    self.df = df
    self.img_dir = Path(img_dir)
    self.transform = transform
    self.all_images = pd.read_csv('serengeti/dataframes/all_images.csv')

  def __len__(self):
    return len(self.df)

  def __getitem__(self,idx):
    row = self.df.iloc[idx]
    capture_event_id = row["CaptureEventID"]
    captures = self.all_images[self.all_images["CaptureEventID"] == capture_event_id]
    relative_path = capture_event_id + "_" + captures["URL_Info"].iloc[len(captures) // 2].split("/")[-1]    
    img_path = self.img_dir / relative_path
    image = Image.open(img_path).convert("RGB")
    label = row["label"]
    if self.transform: image = self.transform(image)
    return image, label
  
class AugmentedDataset(Dataset):
  """Dataset wrapper that applies additional augmentation transforms"""
  def __init__(self, base_dataset, indices=None, augment_transform=None):
    self.base_dataset = base_dataset
    self.indices = indices if indices is not None else list(range(len(base_dataset)))
    self.augment_transform = augment_transform
  
  def __len__(self):
    return len(self.indices)
  
  def __getitem__(self, idx):
    actual_idx = self.indices[idx]
    
    # Get the original image path and label
    if hasattr(self.base_dataset, 'dataset'):  # If base is also a Subset
      subject_id = self.base_dataset.dataset.df.iloc[actual_idx]['subject_id']
      img_path = str(subject_id) + ".jpg"
      label = self.base_dataset.dataset.df.iloc[actual_idx]['label']
      img_dir = self.base_dataset.dataset.img_dir
    else:
      subject_id = self.base_dataset.df.iloc[actual_idx]['subject_id']
      img_path = str(subject_id) + ".jpg"
      label = self.base_dataset.df.iloc[actual_idx]['label']
      img_dir = self.base_dataset.img_dir
    
    # Load and process image
    from PIL import Image
    image = Image.open(os.path.join(img_dir, img_path)).convert('RGB')
    
    # Apply augmentation if provided (before the base transform)
    if self.augment_transform:
      image = self.augment_transform(image)
    
    # Apply the base transform (this should include ToTensor and Normalize)
    if hasattr(self.base_dataset, 'transform') and self.base_dataset.transform:
      image = self.base_dataset.transform(image)
    
    return image, label

class AugmentedSerengetiDataset(Dataset):
  """Dataset wrapper that applies additional augmentation transforms for Serengeti data"""
  def __init__(self, base_dataset, indices=None, augment_transform=None):
    self.base_dataset = base_dataset
    self.indices = indices if indices is not None else list(range(len(base_dataset)))
    self.augment_transform = augment_transform
    self.all_images = pd.read_csv('serengeti/dataframes/all_images.csv')

  def __len__(self):
    return len(self.indices)

  def __getitem__(self, idx):
    actual_idx = self.indices[idx]

    # Get the original CaptureEventID and label
    if hasattr(self.base_dataset, 'dataset'):  # If base is also a Subset
      capture_event_id = self.base_dataset.dataset.df.iloc[actual_idx]['CaptureEventID']
      label = self.base_dataset.dataset.df.iloc[actual_idx]['label']
      img_dir = self.base_dataset.dataset.img_dir
    else:
      capture_event_id = self.base_dataset.df.iloc[actual_idx]['CaptureEventID']
      label = self.base_dataset.df.iloc[actual_idx]['label']
      img_dir = self.base_dataset.img_dir

    captures = self.all_images[self.all_images["CaptureEventID"] == capture_event_id]
    relative_path = capture_event_id + "_" + captures["URL_Info"].iloc[len(captures) // 2].split("/")[-1]
    img_path = img_dir / relative_path
    
    image = Image.open(img_path).convert("RGB")
    
    if self.augment_transform: image = self.augment_transform(image)

    # Apply the base transform (this should include ToTensor and Normalize)
    if hasattr(self.base_dataset, 'transform') and self.base_dataset.transform:
      image = self.base_dataset.transform(image)

    return image, label