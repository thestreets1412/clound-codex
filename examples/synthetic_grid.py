import cv2
import numpy as np


def make_grid(flags, *, lines=True):
    image = np.full((40*len(flags), 640, 3), 255, np.uint8)
    for i, ng in enumerate(flags):
        y = i*40
        if ng:
            image[y:y+40, 480:] = (0,0,255)
        cv2.putText(image, f"PARAM{i}", (8,y+27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 1, cv2.LINE_AA)
        cv2.putText(image, "12.34" if ng else "8.00", (490,y+27), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255,255,255) if ng else (0,0,0), 1, cv2.LINE_AA)
        if lines:
            cv2.line(image,(0,y),(479,y),(110,110,110),1)
    return image
