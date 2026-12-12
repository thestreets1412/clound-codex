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


def make_sequential_grid(flags, *, ng_round=1, lines=True, visible_rounds=None,
                         highlight_hsv=(164,235,255)):
    """Fixed 960px canvas; unexecuted measurement columns are neutral blank."""
    if ng_round not in (1,2,3,None):
        raise ValueError("Invalid round")
    visible = visible_rounds if visible_rounds is not None else (ng_round or 3)
    if not 1 <= visible <= 3 or (ng_round is not None and ng_round > visible):
        raise ValueError("Invalid visible rounds")
    image = np.full((40*len(flags),960,3),255,np.uint8)
    color = tuple(int(v) for v in cv2.cvtColor(
        np.array([[highlight_hsv]],np.uint8),cv2.COLOR_HSV2BGR)[0,0])
    image[:,480+160*visible:] = (220,220,220)
    for i, flag in enumerate(flags):
        y=i*40
        cv2.putText(image,f"PARAM{i}",(8,y+27),cv2.FONT_HERSHEY_SIMPLEX,
                    .65,(0,0,0),1,cv2.LINE_AA)
        for j in range(visible):
            x=480+160*j
            failed=bool(flag and j+1==ng_round)
            if failed:
                image[y:y+40,x:x+160]=color
            value=f"{j+1}{i}.34" if failed else f"{j+1}.00"
            cv2.putText(image,value,(x+10,y+27),cv2.FONT_HERSHEY_SIMPLEX,
                        .65,(255,255,255) if failed else (0,0,0),1,cv2.LINE_AA)
        if lines:
            cv2.line(image,(0,y),(479,y),(110,110,110),1)
    return image
