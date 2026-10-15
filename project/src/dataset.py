import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

class SignaturePairDataset(Dataset):
    """
    Fast PyTorch Dataset for signature pair verification.
    Uses vectorised numpy array loading for fast CPU processing.
    """
    def __init__(self, csv_file: str or Path, processed_dir: str or Path = "processed"):
        self.csv_path = Path(csv_file)
        self.processed_dir = Path(processed_dir)
        self.processed_imgs_dir = self.processed_dir / "processed"
        self.pairs = self._load_csv()

    def _load_csv(self):
        pairs = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row["label"] = float(row["label"])
                pairs.append(row)
        return pairs

    def _resolve_img_path(self, split: str, user_id: str, img_name: str) -> Path:
        gen_path = self.processed_imgs_dir / split / "genuine" / f"{user_id}_{img_name}"
        if gen_path.exists():
            return gen_path
        forg_path = self.processed_imgs_dir / split / "forged" / f"{user_id}_{img_name}"
        if forg_path.exists():
            return forg_path
        raise FileNotFoundError(f"Signature image not found for user {user_id}: {img_name} in split {split}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs[idx]
        split = self.csv_path.stem.split("_")[0]  # e.g., 'train', 'val', 'test'
        
        path1 = self._resolve_img_path(split, row["user1"], row["img1"])
        path2 = self._resolve_img_path(split, row["user2"], row["img2"])

        # Load images as numpy arrays directly for maximum speed
        with Image.open(path1) as im1:
            arr1 = np.array(im1.convert("L"), dtype=np.float32) / 255.0
            img1_tensor = torch.from_numpy(arr1).unsqueeze(0)  # Shape: (1, H, W)

        with Image.open(path2) as im2:
            arr2 = np.array(im2.convert("L"), dtype=np.float32) / 255.0
            img2_tensor = torch.from_numpy(arr2).unsqueeze(0)  # Shape: (1, H, W)

        label_tensor = torch.tensor(row["label"], dtype=torch.float32)

        return img1_tensor, img2_tensor, label_tensor
