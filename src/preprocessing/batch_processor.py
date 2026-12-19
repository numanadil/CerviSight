import sys
from pathlib import Path
import pandas as pd
import cv2

from src.preprocessing.preprocessor import CervixPreprocessor

class BatchProcessor:

    # Initialization
    def __init__(self,
                 dataset_path):

        self.dataset_path = Path(
                                dataset_path
                            )

        self.image_dir = (
            self.dataset_path / "images"
        )

        self.output_dir = (
            self.dataset_path / "processed"
        )

        self.output_dir.mkdir(
            exist_ok=True
        )

        self.csv_path = (
            self.dataset_path /
            "metadata.csv"
        )

        self.processor = CervixPreprocessor()

    # Load CSV 
    def load_metadata(self):

        df = pd.read_csv(
            self.csv_path
            )

        return df
    
    # Process one row
    def process_row(self, row):

        pre_path = self.image_dir / row["pre_image"]

        post_path = self.image_dir / row["post_image"]

        if not pre_path.exists():
            print(f"Missing {pre_path}")
            return

        if not post_path.exists():
            print(f"Missing {post_path}")
            return


        pre_img, post_img = self.processor.process_pair(

                            pre_path,
                            post_path
                        )


        pre_save = self.output_dir / row["pre_image"]

        post_save = self.output_dir / row["post_image"]


        self.processor.save_image(
                pre_img,
                pre_save
        )

        self.processor.save_image(
                post_img,
                post_save
        )

    # Run Loop
    def run(self, test_mode=False, n_samples=3):

        df = self.load_metadata()

        if test_mode:
            print("Running test mode...")
            df = df.head(n_samples)

        total = len(df)

        for idx, row in df.iterrows():
            print(
                f"Processing {idx+1}/{total}"
            )
            self.process_row(row)


        print("Batch processing complete.")