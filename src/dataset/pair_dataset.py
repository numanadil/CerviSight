from pathlib import Path
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class CervixPairDataset(Dataset):

    def __init__(
            self,
            split="train",
            csv_path=None,
            image_dir=None,
            config=None,
            transform=None
        ):

        """
        Dataset for paired pre/post images.

        Parameters
        ----------
        split : str
            Dataset split: "train", "val", or "test".
        csv_path : str or Path, optional
            Explicit path to the split CSV file.
        image_dir : str or Path, optional
            Explicit path to the image directory.
        config : object, optional
            Configuration object containing data paths.
        transform : callable, optional
            Pairwise image augmentation/transformation.
        """

        self.split = split
        self.transform = transform
        self.config = config

        # ---------------------------------------------------
        # Path Resolution from Config or Defaults
        # ---------------------------------------------------
        if config is not None:
            # Check for DATA_DIR or PROCESSED_DIR from config
            data_dir = getattr(config, "DATA_DIR", Path("dataset"))
            raw_image_dir = getattr(config, "RAW_IMAGE_DIR", data_dir / "images")

            # Fallback for csv_path (reads train.csv / val.csv directly inside dataset/)
            if csv_path is None:
                csv_path = data_dir / f"{split}.csv"

            if image_dir is None:
                image_dir = raw_image_dir
        else:
            # Standalone fallbacks when no config object is provided
            if csv_path is None:
                csv_path = Path(f"dataset/{split}.csv")
            if image_dir is None:
                image_dir = Path("dataset/images")

        self.df = pd.read_csv(csv_path)
        self.image_dir = Path(image_dir)

        # Standard ImageNet normalization (compatible with PyTorch backbone models)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    # Length
    def __len__(self):
        return len(self.df)
    
    # Load Image Function (PyTorch models expects RGB)
    def load_image(self, image_path):

        """
        Load image using OpenCV and convert BGR -> RGB.
        """

        img = cv2.imread(
                str(image_path)
            )
        if img is None:
            raise FileNotFoundError(f"Could not load image at {image_path}")
        img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )
        return img
    
    # Explicit Labels
    def get_labels(self, row):

        """
        Extract clinical task labels matching config.TASKS.
        """

        labels = {
            "acetowhite":
                torch.tensor(int(row["acetowhite_intensity"]), dtype=torch.long),

            "lesion_margin":
                torch.tensor(int(row["lesion_margin"]), dtype=torch.long),

            "lesion_size":
                torch.tensor(int(row["lesion_size"]), dtype=torch.long),

            "scj":
                torch.tensor(int(row["scj_tz_involvement"]), dtype=torch.long),

            "surface_lesion":
                torch.tensor(int(row["surface_aw_lesion"]), dtype=torch.long),

            "contact_bleeding":
                torch.tensor(int(row["contact_bleeding"]), dtype=torch.long),

            "total_score":
                torch.tensor(int(row["total_score"]), dtype=torch.long),

            "final_class":
                torch.tensor(int(row["final_class"]), dtype=torch.long)
        }

        # Optional composite targets if present in dataframe
        if "total_score" in row:
            labels["total_score"] = torch.tensor(int(row["total_score"]), dtype=torch.long)
        if "final_class" in row:
            labels["final_class"] = torch.tensor(int(row["final_class"]), dtype=torch.long)
        
        return labels
    
    # Helps Custom class act like built in lists, sictionaries or sequences
    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        pre_path = self.image_dir / row["pre_image"]
        post_path = self.image_dir / row["post_image"]

        pre_img = self.load_image(pre_path)
        post_img = self.load_image(post_path)

        # Apply paired spatial transformations (e.g. Flips, Rotations)
        if self.transform:
            pre_img, post_img = self.transform(
                            pre_img,
                            post_img
                        )
            
        # Optional resize to config.IMAGE_SIZE if needed
        if self.config and hasattr(self.config, "IMAGE_SIZE"):
            target_size = (self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
            if (pre_img.shape[1], pre_img.shape[0]) != target_size:
                pre_img = cv2.resize(pre_img, target_size, interpolation=cv2.INTER_LINEAR)
                post_img = cv2.resize(post_img, target_size, interpolation=cv2.INTER_LINEAR)

        # Convert to Tensor (H,W,C -> C,H,W)
        pre_tensor = torch.tensor(
                    pre_img,
                    dtype=torch.float32
                 ).permute(2,0,1) / 255.0

        post_tensor = torch.tensor(
                    post_img,
                    dtype=torch.float32
                  ).permute(2,0,1) / 255.0
        
        pre_tensor = self.normalize(pre_tensor)
        post_tensor = self.normalize(post_tensor)

        # Extract labels using your helper function
        labels = self.get_labels(row)

        return {
            "case_id": row["case_id"],
            "pre_image_name": row["pre_image"],
            "post_image_name": row["post_image"],
            "pre_image": pre_tensor,
            "post_image": post_tensor,
            "targets": labels
        }