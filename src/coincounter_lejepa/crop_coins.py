import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

from coincounter_lejepa.train_lejepa import UnlabeledCoinsDataset

def crop_from_coco(split_dir: str, out_dir: str, padding: float = 0.08, min_size: int = 32):
    split_path = Path(split_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ann_file = split_path / "_annotations.coco.json"
    if not ann_file.exists():
        print(f"Přeskakuji {split_dir} – nenalezen {ann_file.name}")
        return

    with open(ann_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images = {img["id"]: img for img in coco["images"]}
    saved = 0

    for ann in coco["annotations"]:
        img_info = images.get(ann["image_id"])
        if not img_info:
            continue

        img_file = split_path / img_info["file_name"]
        if not img_file.exists():
            continue

        # COCO bbox: [x, y, width, height]
        x, y, w, h = ann["bbox"]
        if w < min_size or h < min_size:
            continue

        with Image.open(img_file).convert("RGB") as im:
            iw, ih = im.size
            pad_x = w * padding
            pad_y = h * padding

            left = max(0, int(x - pad_x))
            top = max(0, int(y - pad_y))
            right = min(iw, int(x + w + pad_x))
            bottom = min(ih, int(y + h + pad_y))

            crop = im.crop((left, top, right, bottom))
            out_name = f"{img_file.stem}_ann{ann['id']}.jpg"
            crop.save(out_path / out_name, quality=95)
            saved += 1

    print(f"{split_dir} -> uloženo {saved} výřezů do {out_dir}")


def crop_coins():
    crop_from_coco("./coins-data/train", "./coins-cropped/train", padding=0.08)
    crop_from_coco("./coins-data/valid", "./coins-cropped/valid", padding=0.08)
    crop_from_coco("./coins-data/test", "./coins-cropped/test", padding=0.08)