"""For each test picture, ask a running ArchAI's layout model where the picture is (as the app does), and save that crop.

Usage: python find_regions.py <base url of the frontend, e.g. http://127.0.0.1:3000>
"""
import json, sys, time, urllib.request, uuid
from pathlib import Path
from PIL import Image
H = sys.argv[1].rstrip("/")
HDR = {"Origin": H, "Sec-Fetch-Site": "same-origin", "User-Agent": "archai-vision-eval"}
ORDER = ["Illustrations", "Historiated", "Inhabited", "Zoo - Anthropomorphic", "GraphicZone", "Diagram"]
SKIP = {"catherine"}  # a panel painting, not a manuscript
manifest = json.loads(Path("manifest.json").read_text())
Path("crops").mkdir(exist_ok=True)
out = []
for e in manifest:
    if e["id"] in SKIP:
        continue
    img = (Path("images") / e["file"]).read_bytes()
    b = "----archai" + uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in (("confidence", "0.25"), ("iou", "0.3"))]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{e["file"]}"\r\nContent-Type: image/jpeg\r\n\r\n'.encode() + img + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    req = urllib.request.Request(H + "/api/predict/single", data=b"".join(parts), headers={**HDR, "Content-Type": f"multipart/form-data; boundary={b}"}, method="POST")
    coco = json.loads(urllib.request.urlopen(req, timeout=300).read())["coco_json"]
    names = {c["id"]: c["name"] for c in coco["categories"]}
    found = [(ORDER.index(names[a["category_id"]]), -(a["bbox"][2] * a["bbox"][3]), names[a["category_id"]], a["bbox"]) for a in coco["annotations"] if names[a["category_id"]] in ORDER]
    im = Image.open(Path("images") / e["file"]).convert("RGB")
    marked = sorted({names[a["category_id"]] for a in coco["annotations"]})
    if found:
        _, _, label, (x, y, w, h) = sorted(found)[0]
        box = [int(x), int(y), int(x + w), int(y + h)]
    else:
        label, box = "(whole image: no picture region marked)", [0, 0, im.width, im.height]
    im.crop(box).save(Path("crops") / e["file"], quality=92)
    share = round((box[2] - box[0]) * (box[3] - box[1]) / (im.width * im.height), 2)
    out.append({"id": e["id"], "file": e["file"], "label": label, "bbox_xyxy": box, "share_of_image": share, "marked": marked})
    print(f'{e["file"]}: {label} {box} ({share} of the image) | marked: {", ".join(marked)}', flush=True)
    time.sleep(5.5)
Path("regions.json").write_text(json.dumps(out, indent=1))
