import cv2
import numpy as np
from pathlib import Path

class CervixPreprocessor:

    def __init__(self,
                 target_size=512):

        self.target_size = target_size

    # Load Image
    def load_image(self,image_path):

        img = cv2.imread(str(image_path))

        if img is None:

            raise ValueError(
            f"Cannot read image: {image_path}"
            )

        return img
    
    # Remove Black Border (Find non-black pixels and crop only meaningful region)
    def remove_black_border(self,image):

        gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        _,thresh = cv2.threshold(
                    gray,
                    10,
                    255,
                    cv2.THRESH_BINARY
               )

        coords = cv2.findNonZero(thresh)

        if coords is None:
            return image

        x,y,w,h = cv2.boundingRect(coords)

        cropped = image[y:y+h,x:x+w]

        return cropped
    
    # Resize (Standardization)
    def resize_preserve_aspect(self, image):

        h, w = image.shape[:2]
        scale = self.target_size / max(h, w)

        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(
                    image,
                    (new_w, new_h)
                )

        return resized
    
    # Padding for No Distortion
    def pad_image(self, image):

        h, w = image.shape[:2]

        top = (self.target_size - h) // 2
        bottom = self.target_size - h - top

        left = (self.target_size - w) // 2
        right = self.target_size - w - left

        mean_color = image.mean(axis=(0,1)).astype(int)

        padded = cv2.copyMakeBorder(

                image,

                top,
                bottom,
                left,
                right,

                cv2.BORDER_CONSTANT,
                value=mean_color.tolist()
            )

        return padded
    
    # Process Single Image
    def process_image(self,image_path):

        img = self.load_image(image_path)

        img = self.remove_black_border(img)

        img = self.resize_preserve_aspect(img)

        img = self.pad_image(img)

        return img
    
    # Process pair (pre and )
    def process_pair(self,
                 pre_path,
                 post_path):

        pre = self.process_image(pre_path)

        post = self.process_image(post_path)

        return pre, post
    
    # Save Image
    def save_image(self,
               image,
               save_path):

        cv2.imwrite(
            str(save_path),
            image
        )