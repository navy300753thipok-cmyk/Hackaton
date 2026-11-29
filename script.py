import numpy as np
import cv2

# เกณฑ์ความมั่นใจของแต่ละแบบ (0 ถึง 1) — กรอบที่คะแนนต่ำกว่านี้ถูกตัดทิ้ง
THRESHOLD = {
    "bottle_broken_large":  0.28,
    "bottle_broken_small":  0.015,
    "bottle_contamination": 0.035,
    "hazelnut_crack":       0.20,
    "hazelnut_cut":         0.30,
    "hazelnut_hole":        0.50,
    "hazelnut_print":       0.005,
    "metal_nut_bent":       0.15,
    "metal_nut_color":      0.04,
    "metal_nut_flip":       0.01,
    "metal_nut_scratch":    0.10,
}


# ช่วงขนาดกรอบที่สมเหตุสมผลตามลักษณะกายภาพของตำหนิแต่ละแบบ (สัดส่วนพื้นที่ต่อทั้งภาพ)
SIZE_RANGE = {
    "bottle_broken_large":  (0.07,   0.98),
    "bottle_broken_small":  (0.0005, 0.28),
    "bottle_contamination": (0.015,  0.45),
    "hazelnut_crack":       (0.015,  0.55),
    "hazelnut_cut":         (0.002,  0.28),
    "hazelnut_hole":        (0.0015, 0.25),
    "hazelnut_print":       (0.01,   0.25),
    "metal_nut_bent":       (0.005,  0.30),
    "metal_nut_color":      (0.005,  0.25),
    "metal_nut_flip":       (0.50,   0.98),
    "metal_nut_scratch":    (0.01,   0.35),
}

MAX_PER_LABEL = {
    "bottle_broken_large":  1,
    "bottle_broken_small":  2,
    "bottle_contamination": 2,
    "hazelnut_crack":       2,
    "hazelnut_cut":         2,
    "hazelnut_hole":        2,
    "hazelnut_print":       1,
    "metal_nut_bent":       2,
    "metal_nut_color":      2,
    "metal_nut_flip":       1,
    "metal_nut_scratch":    3,
}

MAX_BOXES = 8       # แต่ละภาพเก็บไม่เกินกี่กรอบ (คะแนนสูงก่อน)
OVERLAP = 1.0       # ปิด cross-class NMS (ผลการทดลอง exp04 ชี้ว่าสเกลคะแนนแต่ละคลาสต่างกัน)


def iou(a, b):
    """กรอบ a กับ b ทับกันแค่ไหน: 0 = ไม่ทับเลย, 1 = ทับกันพอดี"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _analyze_metal_nut(image, gray):
    """Rotation- & flip-invariant optical & color physics for a metal nut.
    Returns:
      - flipped: upside-down optical signature (softer Sobel grain + brighter inner collar)
      - chroma_mask: abnormal ink/marker color pixels (red/pink/blue/purple) on nut steel
      - dark_ink_mask: dark ink blotch pixels inside nut body (excluding center hole & background)
      - nut_mask: filled foreground mask of the nut
    """
    h, w = gray.shape
    mask = (gray > 40).astype(np.uint8)
    if mask.sum() < 0.1 * h * w:
        return None
    inner_mask = cv2.erode(mask, np.ones((15, 15), np.uint8))
    if inner_mask.sum() < 100:
        return None

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mean = float(np.hypot(gx, gy)[inner_mask > 0].mean())

    ys, xs = np.where(mask > 0)
    cy, cx = float(ys.mean()), float(xs.mean())
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(yy - cy, xx - cx) / min(h, w)
    collar = (dist >= 0.14) & (dist <= 0.22)
    body = (dist >= 0.24) & (dist <= 0.36) & (mask > 0)
    collar_ratio = (float(gray[collar].mean()) / (float(gray[body].mean()) + 1e-6)) if (collar.sum() and body.sum()) else 0.0
    flipped = (grad_mean < 30.5) and (collar_ratio > 0.93)

    # Filled nut silhouette (so dark ink inside the nut isn't confused with outer black background)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if cnts:
        cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    interior = (cv2.erode(filled, np.ones((15, 15), np.uint8)) > 0) & (dist > 0.19)

    r_ch = image[:, :, 0].astype(np.float32)
    g_ch = image[:, :, 1].astype(np.float32)
    b_ch = image[:, :, 2].astype(np.float32)
    chroma_mask = (((r_ch - g_ch) > 12.0) | ((b_ch - g_ch) > 14.0)) & (filled > 0)
    dark_ink_mask = interior & (gray < 48)

    return {
        "flipped": flipped,
        "chroma_mask": chroma_mask,
        "dark_ink_mask": dark_ink_mask,
        "nut_mask": filled > 0,
    }


def _analyze_bottle(image, gray):
    """Rotation- & flip-invariant circular symmetry & optical analysis of a top-down bottle.
    Returns geometric masks (center hole, rim glint) and physical anomaly indicators:
      - hole_contam: foreign material / haze / liquid inside the dark bottle opening
      - rim_broken: specular glass fracture + circular rim asymmetry
      - wide_break: wide angular extent of circular rim breakage (distinguishes large vs small)
    """
    h, w = gray.shape
    bmask = gray < 200
    if bmask.sum() < 0.05 * h * w:
        return None
    ys, xs = np.where(bmask)
    cy, cx = float(ys.mean()), float(xs.mean())
    rad = float(np.sqrt(bmask.sum() / np.pi))
    yy, xx = np.ogrid[:h, :w]
    rn = np.hypot(yy - cy, xx - cx) / (rad + 1e-6)

    hole = rn < 0.41
    rim_glint = (rn >= 0.40) & (rn <= 0.78) & (gray > 175)

    hole_g = gray[hole]
    hole_std = float(hole_g.std()) if hole_g.size else 0.0
    hole_mean = float(hole_g.mean()) if hole_g.size else 0.0
    hole_p99 = float(np.percentile(hole_g, 99)) if hole_g.size else 0.0
    rb_diff = float((image[:, :, 0].astype(np.float32) - image[:, :, 2].astype(np.float32))[hole].mean()) if hole_g.size else 0.0
    hole_contam = (hole_std > 4.2) or (hole_mean > 42.0) or (hole_p99 > 55.0) or (rb_diff > -5.0)

    # Polar sampling of the circular glass rim (72 angles x 24 radii) — rotation & flip invariant
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    radii = np.linspace(0.42, 0.74, 24) * rad
    py = np.clip(np.round(cy + np.outer(radii, np.sin(angles))).astype(int), 0, h - 1)
    px = np.clip(np.round(cx + np.outer(radii, np.cos(angles))).astype(int), 0, w - 1)
    polar = gray[py, px].astype(np.float32)
    med_prof = np.median(polar, axis=1, keepdims=True)
    dev = np.abs(polar - med_prof).mean(axis=0)
    anom_sectors = int((dev > 12.0).sum())
    max_dev = float(dev.max())

    return {
        "cx": cx, "cy": cy, "rad": rad,
        "hole": hole, "rim_glint": rim_glint,
        "hole_contam": hole_contam,
        "rim_broken": max_dev > 25.0,
        "anom_sectors": anom_sectors,
    }


def my_filter(image, detections):
    """เลือกกรอบที่จะเก็บไว้ — เรียกทีละภาพ (ทุกกรอบมาจาก OWLv2 ไม่สร้างหรือแก้พิกัด)
    image      : ภาพ (numpy RGB  สูง x กว้าง x 3)
    detections : [{"label": "metal_nut_bent", "score": 0.31, "box": [x1, y1, x2, y2]}, ...]
    คืนค่า     : list ของกรอบที่เก็บ (หน้าตาเหมือน detections)
    """
    if not detections:
        return []
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    first_lbl = detections[0]["label"]
    is_metal_nut = first_lbl.startswith("metal_nut_")
    is_hazelnut = first_lbl.startswith("hazelnut_")
    is_bottle = first_lbl.startswith("bottle_")

    nut = _analyze_metal_nut(image, gray) if is_metal_nut else None
    nut_flipped = nut["flipped"] if nut is not None else False
    bot = _analyze_bottle(image, gray) if is_bottle else None

    white_mask = None
    if is_hazelnut:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        white_mask = (hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 70)

    keep = []
    print_cands = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        size = (x2 - x1) * (y2 - y1) / (w * h)
        lbl = d["label"]

        if d["score"] < THRESHOLD[lbl]:
            continue
        lo, hi = SIZE_RANGE[lbl]
        if size < lo or size > hi:
            continue

        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(w, int(round(x2))), min(h, int(round(y2)))
        area = max(1, (ix2 - ix1) * (iy2 - iy1))

        if lbl == "metal_nut_flip":
            if not nut_flipped:
                continue
        elif is_metal_nut and nut_flipped:
            continue
        elif lbl == "metal_nut_color" and nut is not None:
            cpx = int(nut["chroma_mask"][iy1:iy2, ix1:ix2].sum())
            dpx = int(nut["dark_ink_mask"][iy1:iy2, ix1:ix2].sum())
            has_chroma = (cpx >= 600) and ((cpx / area) >= 0.05)
            has_dark_ink = (dpx >= 1000) and ((dpx / area) >= 0.04)
            if not (has_chroma or has_dark_ink):
                continue
        elif lbl == "hazelnut_print":
            wpx = int(white_mask[iy1:iy2, ix1:ix2].sum())
            if wpx >= 1200 and (wpx / area) >= 0.05:
                print_cands.append((wpx, d))
            continue
        elif is_bottle and bot is not None:
            bcx, bcy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
            brn = float(np.hypot(bcx - bot["cx"], bcy - bot["cy"]) / (bot["rad"] + 1e-6))
            glint_px = int(bot["rim_glint"][iy1:iy2, ix1:ix2].sum())
            in_hole = bot["hole"][iy1:iy2, ix1:ix2]
            hole_ov = float(in_hole.sum()) / area
            box_hole_p99 = float(np.percentile(gray[iy1:iy2, ix1:ix2][in_hole], 99)) if in_hole.sum() > 20 else 0.0

            if lbl == "bottle_contamination":
                # ต้องมีสัญญาณสิ่งปนเปื้อนในช่องกลางขวด และกรอบต้องทับช่องกลางหรือมีวัตถุสว่างยื่นเข้าไป
                if not (bot["hole_contam"] or box_hole_p99 >= 58.0):
                    continue
                if hole_ov < 0.12 and box_hole_p99 < 58.0:
                    continue
            elif lbl == "bottle_broken_large":
                # ปากขวดแตกใหญ่: ต้องมีความไม่สมมาตรของวงปากขวดกว้าง + แสงสะท้อนรอยแตก + ไม่ใช่ขวดปนเปื้อน
                if bot["hole_contam"] or not bot["rim_broken"]:
                    continue
                if bot["anom_sectors"] < 10 or glint_px < 250:
                    continue
            elif lbl == "bottle_broken_small":
                # ปากขวดบิ่นเล็ก: กรอบอยู่บนวงขอบปากขวด + มีประกายรอยบิ่น + ไม่ใช่ขวดปนเปื้อนหรือแตกใหญ่
                if bot["hole_contam"] or not bot["rim_broken"]:
                    continue
                if brn < 0.28 or brn > 0.74 or glint_px < 120:
                    continue
        keep.append(d)

    if print_cands:
        print_cands.sort(key=lambda x: x[0], reverse=True)
        keep.append(print_cands[0][1])

    # หากขวดตรวจพบว่าปากแตกใหญ่ (broken_large) แล้ว ไม่ต้องทักซ้ำเป็น broken_small
    if is_bottle and any(d["label"] == "bottle_broken_large" for d in keep):
        keep = [d for d in keep if d["label"] != "bottle_broken_small"]

    keep.sort(key=lambda d: d["score"], reverse=True)

    final = []
    counts = {}
    for d in keep:
        lbl = d["label"]
        if counts.get(lbl, 0) >= MAX_PER_LABEL[lbl]:
            continue
        if OVERLAP < 1.0 and any(iou(d["box"], k["box"]) > OVERLAP for k in final):
            continue
        counts[lbl] = counts.get(lbl, 0) + 1
        final.append(d)
    return final[:MAX_BOXES]


def my_draw(image, found, answers):
    """วาดผลลัพธ์ด้วย OpenCV แล้วคืนภาพ (RGB)
    found : กรอบที่เก็บไว้    answers : คำตอบ (มีเฉพาะชุดฝึก)
    """
    img = image.copy()
    t = max(2, img.shape[0] // 300)                  # ความหนาเส้นตามขนาดภาพ
    for a in answers:                                # คำตอบ: เส้นขาวทับเส้นเขียว
        x1, y1, x2, y2 = map(int, a["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), t + 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 200, 120), t)
    for d in found:                                  # ที่หาเจอ: กรอบส้ม + ชื่อ + คะแนน
        x1, y1, x2, y2 = map(int, d["box"])
        color = (255, 140, 0)                        # (R, G, B)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t + 1)
        text = d["label"].split("_")[-1] + f' {d["score"]:.2f}'
        cv2.putText(img, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    t / 3, color, max(1, t // 2), cv2.LINE_AA)
    return img
