import random
import cv2
import numpy as np

class PairAugmentation:

    def __init__(
            self,
            train=True,
            flip_prob=0.5,
            rotation_limit=10
    #       brightness_limit=0.05,
    #       contrast_limit=0.05
        ):

        """
        Paired data augmentation for dual pre/post-VIA images.

        Parameters
        ----------
        train : bool
            If True, applies spatial augmentations. If False, operates as an identity function.
        flip_prob : float
            Probability of horizontal flip.
        rotation_limit : int or float
            Max rotation angle in degrees (-rotation_limit, +rotation_limit).
        """

        self.train = train
        self.flip_prob = flip_prob
        self.rotation_limit = rotation_limit
    #   self.brightness_limit = brightness_limit
    #   self.contrast_limit = contrast_limit

    # Horizontal Flip (Same Flip alpplied to both images)
    def horizontal_flip(self, pre_img, post_img):

        """
        Apply identical horizontal flip to both images.
        """

        if random.random() < self.flip_prob:
            pre_img = cv2.flip(pre_img, 1)
            post_img = cv2.flip(post_img, 1)

        return pre_img, post_img
    
    # Rotation (Same angle for both images)
    def rotate_pair(self, pre_img, post_img):

        """
        Apply identical affine rotation to both images.
        """

        angle = random.uniform(
                    -self.rotation_limit,
                    self.rotation_limit
                )

        h, w = pre_img.shape[:2]

        matrix = cv2.getRotationMatrix2D(
                    (w//2, h//2),
                    angle,
                    1.0
                )

        pre_img = cv2.warpAffine(
                    pre_img,
                    matrix,
                    (w,h),
                    borderMode=cv2.BORDER_REPLICATE
                )

        post_img = cv2.warpAffine(
                    post_img,
                    matrix,
                    (w,h),
                    borderMode=cv2.BORDER_REPLICATE
                )

        return pre_img, post_img
    
    # Brightness Adjustment (Same factor for both)
    #def adjust_brightness(self, pre_img, post_img):

    #   factor = random.uniform(
    #            1-self.brightness_limit,
    #           1+self.brightness_limit
    #        )

    #    pre_img = np.clip(
    #                pre_img * factor,
    #                0,
    #               255
    #            ).astype(np.uint8)

    #    post_img = np.clip(
    #                post_img * factor,
    #                0,
    #                255
    #            ).astype(np.uint8)

    #    return pre_img, post_img
    
    # Contrast Adjustment (Same factor for both)
    #def adjust_contrast(self, pre_img, post_img):

    #    factor = random.uniform(
    #            1-self.contrast_limit,
    #            1+self.contrast_limit
    #        )

    #    pre_img = np.clip(
    #                (pre_img-128)*factor +128,
    #                0,
    #                255
    #            ).astype(np.uint8)

    #    post_img = np.clip(
    #                (post_img-128)*factor +128,
    #                0,
    #                255
    #            ).astype(np.uint8)

    #    return pre_img, post_img
    
    # Call Function (Apply all augmentations)
    def __call__(self, pre_img, post_img):

        # Skip spatial augmentations if validation / evaluation mode
        if not self.train:
            return pre_img, post_img

        pre_img, post_img = self.horizontal_flip(
                            pre_img,
                            post_img
                        )

        pre_img, post_img = self.rotate_pair(
                            pre_img,
                            post_img
                        )

    #    pre_img, post_img = self.adjust_brightness(
    #                        pre_img,
    #                        post_img
    #                    )

    #    pre_img, post_img = self.adjust_contrast(
    #                        pre_img,
    #                        post_img
    #                    )

        return pre_img, post_img