from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path

class AnimalDataset(Dataset):
    def __init__(self, df, img_dir, transform=None, crop_left=0, crop_top=0, crop_right=0, crop_bottom=0):
        self.df = df
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.crop_left = crop_left
        self.crop_top = crop_top
        self.crop_right = crop_right
        self.crop_bottom = crop_bottom

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.img_dir / f"{row['subject_id']}.jpg"
        image = Image.open(img_path).convert("RGB")
        W, H = image.size

        cl, ct, cr, cb = self.crop_left, self.crop_top, self.crop_right, self.crop_bottom
        image = image.crop((cl, ct, W - cr, H - cb))
        new_W = W - cl - cr
        new_H = H - ct - cb
        
        x1, y1, x2, y2 = row["bbox"]
        x1 = x1 * W
        x2 = x2 * W
        y1 = y1 * H
        y2 = y2 * H
        x1 -= cl
        x2 -= cl
        y1 -= ct
        y2 -= ct
        x1 = max(0, min(new_W, x1))
        x2 = max(0, min(new_W, x2))
        y1 = max(0, min(new_H, y1))
        y2 = max(0, min(new_H, y2))
        image = image.crop((int(x1), int(y1), int(x2), int(y2)))
        label = row["label"]
        if self.transform: image = self.transform(image)
        return image, label