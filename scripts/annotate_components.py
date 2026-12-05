#!/usr/bin/env python3
"""Draw class-coded bounding boxes on a breadboard frame and write YOLO labels."""

from pathlib import Path

import cv2

CLASSES = [
    "electrolytic_capacitor",  # 0
    "crystal_oscillator",  # 1
    "imu_breakout",  # 2  purple GY-style IMU (MPU-6050 class)
    "ic_dip8",  # 3
    "usb_uart",  # 4  green CH340/CP2102-style serial module
    "header_pin",  # 5
]

# Distinct BGR colors per class
COLORS = [
    (0, 140, 255),  # orange
    (255, 180, 0),  # cyan
    (180, 0, 255),  # magenta
    (0, 220, 220),  # yellow
    (80, 200, 80),  # green
    (40, 40, 220),  # red
]

# Pixel boxes (x1, y1, x2, y2) on the 720x1280 frame, from a coordinate grid
BOXES = [
    (0, (276, 298, 350, 370)),
    (0, (376, 298, 450, 370)),
    (1, (302, 488, 426, 548)),
    (1, (302, 566, 426, 620)),
    (2, (300, 698, 438, 848)),
    (3, (286, 902, 354, 982)),
    (4, (258, 1062, 468, 1182)),
    (5, (508, 408, 546, 448)),
]


def to_yolo(box, w, h):
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) / 2) / w
    yc = ((y1 + y2) / 2) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return xc, yc, bw, bh


def draw(img, boxes):
    out = img.copy()
    h, w = out.shape[:2]
    used = []
    for i, (cls_id, (x1, y1, x2, y2)) in enumerate(boxes):
        color = COLORS[cls_id]
        label = f"{cls_id}:{CLASSES[cls_id]}"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
        candidates = [
            (x1, y1 - 8),
            (x2 - tw - 8, y1 - 8),
            (x1, y2 + th + 8),
            (min(x2 + 6, w - tw - 10), y1 + th + 4),
        ]
        # keep paired same-class labels from stacking on the first box
        if i == 0:
            candidates = [(max(0, x1 - tw - 12), y1 + 18)]
        elif i == 1:
            candidates = [(min(x2 + 6, w - tw - 10), y1 + 18)]
        lx, ly = candidates[0]
        for cx, cy in candidates:
            rect = (cx, cy - th - 6, cx + tw + 8, cy + 4)
            if rect[0] >= 0 and rect[2] < w and rect[1] >= 0 and rect[3] < h:
                lx, ly = cx, cy
                break
        cv2.rectangle(out, (lx, ly - th - 6), (lx + tw + 8, ly + 4), color, -1)
        cv2.putText(out, label, (lx + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        used.append((lx, ly))
    return out


def main():
    src = Path("/home/ubuntu/akash/repos/Veriproc/data/processed/NO_HAND/IMG_2011_00042_t00042.00s.jpg")
    out_dir = Path("/home/ubuntu/akash/repos/Veriproc/data/processed/annotations")
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    annotated = draw(img, BOXES)
    vis_path = out_dir / f"{src.stem}_annotated.jpg"
    cv2.imwrite(str(vis_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    yolo_path = out_dir / f"{src.stem}.txt"
    with yolo_path.open("w") as f:
        for cls_id, box in BOXES:
            xc, yc, bw, bh = to_yolo(box, w, h)
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    names_path = out_dir / "classes.txt"
    names_path.write_text("\n".join(f"{i} {name}" for i, name in enumerate(CLASSES)) + "\n")

    print(f"image  {w}x{h}")
    print(f"vis    {vis_path}")
    print(f"yolo   {yolo_path}")
    print(f"names  {names_path}")


if __name__ == "__main__":
    main()
