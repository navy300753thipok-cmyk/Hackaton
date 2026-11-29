import numpy as np
import cv2

# เกณฑ์ความมั่นใจของแต่ละแบบ (0 ถึง 1) — กรอบที่คะแนนต่ำกว่านี้ถูกตัดทิ้ง
THRESHOLD = {
    "bottle_broken_large":  0.22,
    "bottle_broken_small":  0.015,
    "bottle_contamination": 0.035,
    "hazelnut_crack":       0.055,
    "hazelnut_cut":         0.16,
    "hazelnut_hole":        0.50,
    "hazelnut_print":       0.005,
    "metal_nut_bent":       0.10,
    "metal_nut_color":      0.06,
    "metal_nut_flip":       0.01,
    "metal_nut_scratch":    0.042,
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
    "metal_nut_bent":       (0.005,  0.25),
    "metal_nut_color":      (0.005,  0.25),
    "metal_nut_flip":       (0.50,   0.98),
    "metal_nut_scratch":    (0.015,  0.22),
}

MAX_PER_LABEL = {
    "bottle_broken_large":  1,
    "bottle_broken_small":  1,
    "bottle_contamination": 1,
    "hazelnut_crack":       1,
    "hazelnut_cut":         2,
    "hazelnut_hole":        1,
    "hazelnut_print":       1,
    "metal_nut_bent":       2,
    "metal_nut_color":      1,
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

    # Exposed bare-steel coating-loss map for metal_nut_scratch:
    # Intact galvanized steel has an olive-green tint (G > R) and moderate saturation;
    # scratches scrape off the coating, exposing neutral gray bare steel (drop in G-R & S).
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    gr_tint = g_ch - r_ch
    eroded_fg = cv2.erode(mask, np.ones((11, 11), np.uint8)) > 0
    if eroded_fg.sum() > 100:
        med_sat = float(np.median(sat[eroded_fg]))
        med_gr = float(np.median(gr_tint[eroded_fg]))
    else:
        med_sat, med_gr = 0.0, 0.0
    scraped_mask = eroded_fg & ((med_gr - gr_tint) > 5.0) & ((med_sat - sat) > 10.0) & (gray > 70)

    # C4 4-fold rotational self-symmetry (90/180/270 deg around nut centroid):
    # Use filled outer contour so interior dark ink stains do not create false bent-prong asymmetry.
    m_f = filled.astype(np.float32)
    rot_m = [m_f]
    for ang in (90, 180, 270):
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot_m.append(cv2.warpAffine(m_f, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0))
    med_m = np.median(np.stack(rot_m, axis=0), axis=0)
    shape_asym = np.abs(m_f - med_m) > 0.5

    return {
        "flipped": flipped,
        "chroma_mask": chroma_mask,
        "dark_ink_mask": dark_ink_mask,
        "nut_mask": filled > 0,
        "eroded_fg": eroded_fg,
        "scraped_mask": scraped_mask,
        "gr_tint": gr_tint,
        "sat": sat,
        "med_gr": med_gr,
        "med_sat": med_sat,
        "shape_asym": shape_asym,
        "cx": cx,
        "cy": cy,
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
    # Clean / broken-rim bottles have hole std <= 4.0, mean <= 40.0, p99 <= 50.0, R-B <= -9.2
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

    # Inner circular lip integrity (rn in [0.38..0.58]): intact bottles have 0 anomalous sectors!
    radii_in = np.linspace(0.38, 0.58, 20) * rad
    py_in = np.clip(np.round(cy + np.outer(radii_in, np.sin(angles))).astype(int), 0, h - 1)
    px_in = np.clip(np.round(cx + np.outer(radii_in, np.cos(angles))).astype(int), 0, w - 1)
    polar_in = gray[py_in, px_in].astype(np.float32)
    dev_in = np.abs(polar_in - np.median(polar_in, axis=1, keepdims=True)).mean(axis=0)
    inner_hot = int((dev_in > 10.0).sum())

    return {
        "cx": cx, "cy": cy, "rad": rad,
        "hole": hole, "rim_glint": rim_glint,
        "hole_contam": hole_contam,
        "rim_broken": (max_dev > 24.0) and (inner_hot >= 2),
        "anom_sectors": anom_sectors,
        "dev": dev,
    }


def _analyze_hazelnut(image, gray):
    """Rotation- & flip-invariant optical & surface analysis of a hazelnut on dark background.
    Computes:
      - white_mask: high-V low-S white ink pixels (hazelnut_print)
      - nut_filled: silhouette of the hazelnut
      - interior: eroded silhouette (excludes black background)
      - dark_in: deep shadow / hole pixels inside the hazelnut (gray < 38)
      - grad: Sobel edge magnitude (high on sharp cracks/cuts/holes, low on smooth shell)
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    white_mask = (hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 70)

    nmask = (gray > 32).astype(np.uint8)
    cnts, _ = cv2.findContours(nmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(nmask)
    if cnts:
        cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    interior = cv2.erode(filled, np.ones((15, 15), np.uint8)) > 0
    dark_in = interior & (gray < 38)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    return {
        "white_mask": white_mask,
        "filled": filled > 0,
        "interior": interior,
        "dark_in": dark_in,
        "gx": gx,
        "gy": gy,
        "grad": grad,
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
    hz = _analyze_hazelnut(image, gray) if is_hazelnut else None

    # สำหรับขวด: หาคะแนนสูงสุดของ localized broken_small เพื่อใช้เทียบ relative margin กับ broken_large
    bs_local_max = 0.0
    if is_bottle:
        for d in detections:
            if d["label"] == "bottle_broken_small":
                bx1, by1, bx2, by2 = d["box"]
                bsz = (bx2 - bx1) * (by2 - by1) / (w * h)
                if SIZE_RANGE["bottle_broken_small"][0] <= bsz <= SIZE_RANGE["bottle_broken_small"][1]:
                    if d["score"] > bs_local_max:
                        bs_local_max = d["score"]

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
        bw, bh = max(1, ix2 - ix1), max(1, iy2 - iy1)
        area = bw * bh
        aspect = max(bw, bh) / max(1, min(bw, bh))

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
        elif lbl == "metal_nut_bent" and nut is not None:
            # ตรวจสอบสมมาตรการหมุน 4 ด้าน (C4): ขาที่งอจะทำลายสมมาตรขอบนอกอย่างชัดเจน
            bcx, bcy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
            br = float(np.hypot(bcx - nut["cx"], bcy - nut["cy"]) / min(h, w))
            sh_px = int(nut["shape_asym"][iy1:iy2, ix1:ix2].sum())
            if br < 0.28 or sh_px < 1100 or (sh_px / area) < 0.10:
                continue
        elif lbl == "metal_nut_scratch" and nut is not None:
            bcx, bcy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
            br = float(np.hypot(bcx - nut["cx"], bcy - nut["cy"]) / min(h, w))
            fg_ov = float(nut["nut_mask"][iy1:iy2, ix1:ix2].sum()) / area
            if br < 0.12 or fg_ov < 0.50:
                continue
            fg_in = nut["eroded_fg"][iy1:iy2, ix1:ix2]
            fg_cnt = int(fg_in.sum())
            if fg_cnt < 50:
                continue
            scr_fr = float(nut["scraped_mask"][iy1:iy2, ix1:ix2].sum()) / fg_cnt
            gr_drop = nut["med_gr"] - float(np.percentile(nut["gr_tint"][iy1:iy2, ix1:ix2][fg_in], 15))
            sat_drop = nut["med_sat"] - float(np.percentile(nut["sat"][iy1:iy2, ix1:ix2][fg_in], 15))
            if d["score"] >= 0.055:
                if scr_fr < 0.08 or gr_drop < 5.5 or sat_drop < 10.5:
                    continue
            else:
                # คะแนน OWLv2 ปานกลาง (0.042-0.055): ต้องเห็นร่องรอยสีเคลือบหลุดชัดเจนกว่าปกติ
                if scr_fr < 0.11 or gr_drop < 7.5 or sat_drop < 13.0:
                    continue
        elif is_hazelnut and hz is not None:
            if lbl == "hazelnut_print":
                wpx = int(hz["white_mask"][iy1:iy2, ix1:ix2].sum())
                if wpx >= 1200 and (wpx / area) >= 0.05:
                    print_cands.append((wpx, d))
                continue
            in_crop = hz["interior"][iy1:iy2, ix1:ix2]
            if in_crop.sum() < 20:
                continue
            nov = float(hz["filled"][iy1:iy2, ix1:ix2].sum()) / area
            dpx = int(hz["dark_in"][iy1:iy2, ix1:ix2].sum())
            dfrac = dpx / area
            g_in = hz["grad"][iy1:iy2, ix1:ix2][in_crop]
            g95 = float(np.percentile(g_in, 95))
            gmn = float(g_in.mean())
            min_in = int(gray[iy1:iy2, ix1:ix2][in_crop].min())

            if lbl == "hazelnut_cut":
                # รอยบาก/รอยตัด: คมชัด (g95 สูง) เผยเนื้อในเปลือกสว่าง ไม่ใช่หลุมดำ/ฐานมืด (dfrac ต่ำ)
                # และมีทิศทางเส้นชัดเจนตาม 2D Structure Tensor Coherence (แยกออกจากขั้วเมล็ดหยาบ/รูกลม)
                if dfrac > 0.03 or g95 < 58.0 or size > 0.23:
                    continue
                cgx = hz["gx"][iy1:iy2, ix1:ix2]
                cgy = hz["gy"][iy1:iy2, ix1:ix2]
                jxx = float((cgx * cgx).mean())
                jyy = float((cgy * cgy).mean())
                jxy = float((cgx * cgy).mean())
                coherence = float(np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-6))
                if coherence < 0.235:
                    continue
            elif lbl == "hazelnut_hole":
                # รูเจาะ: ทรงค่อนข้างกลม (aspect <= 1.65) มีความมืดลึกข้างในและขอบคม
                if aspect > 1.65 or dpx < 400 or min_in > 26 or g95 < 50.0:
                    continue
            elif lbl == "hazelnut_crack":
                # เปลือกแตก: อยู่บนตัวเมล็ด (nov สูง) มีขอบรอยแตกคมชัดและเงาแตกลึก (ตัดเปลือกเรียบปกติ)
                if nov < 0.88 or g95 < 54.0 or gmn < 16.0 or min_in > 26 or aspect > 2.2:
                    continue
        elif is_bottle and bot is not None:
            bcx, bcy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
            brn = float(np.hypot(bcx - bot["cx"], bcy - bot["cy"]) / (bot["rad"] + 1e-6))
            glint_px = int(bot["rim_glint"][iy1:iy2, ix1:ix2].sum())
            in_hole = bot["hole"][iy1:iy2, ix1:ix2]
            hole_ov = float(in_hole.sum()) / area
            box_hole_p99 = float(np.percentile(gray[iy1:iy2, ix1:ix2][in_hole], 99)) if in_hole.sum() > 20 else 0.0

            if lbl == "bottle_contamination":
                if not (bot["hole_contam"] or box_hole_p99 >= 58.0):
                    continue
                if hole_ov < 0.12 and box_hole_p99 < 58.0:
                    continue
            elif lbl == "bottle_broken_large":
                if bot["hole_contam"] or not bot["rim_broken"]:
                    continue
                # ปากแตกใหญ่: ไม่สมมาตรหลายมุม + มีประกายรอยแตก + คะแนนนำ localized broken_small ชัดเจน (>= 0.21)
                if bot["anom_sectors"] < 8 or glint_px < 100 or (d["score"] - bs_local_max) < 0.21:
                    continue
            elif lbl == "bottle_broken_small":
                if bot["hole_contam"] or not bot["rim_broken"]:
                    continue
                if brn < 0.25 or brn > 0.78:
                    continue
                # ตรวจสอบว่ามีประกายรอยบิ่น หรือมีความไม่สมมาตรของขอบปากขวดตรงมุมของกรอบนี้จริง
                ang_idx = int(round((np.arctan2(bcy - bot["cy"], bcx - bot["cx"]) % (2 * np.pi)) / (2 * np.pi) * 72)) % 72
                local_dev = max(float(bot["dev"][(ang_idx + k) % 72]) for k in (-2, -1, 0, 1, 2))
                if glint_px < 60 and local_dev < 24.0:
                    continue
        keep.append(d)

    if print_cands:
        print_cands.sort(key=lambda x: x[0], reverse=True)
        # หากมีหมึกพิมพ์สีขาวชัดเจน เก็บเฉพาะกรอบหมึกพิมพ์ (ไม่ให้ทักรอยขาวเป็นรอยตัด/แตกซ้ำ)
        keep = [print_cands[0][1]]

    # ลดกรอบซ้ำข้ามคลาสบนเฮเซลนัท: หากจุดเดียวกันชัดว่าเป็นรูเจาะหรือรอยตัดที่ทรงยาว/คะแนนสูงกว่า ให้ตัด crack ซ้อนทิ้ง
    if is_hazelnut and not print_cands:
        holes = [d for d in keep if d["label"] == "hazelnut_hole"]
        cuts = [d for d in keep if d["label"] == "hazelnut_cut"]
        if holes or cuts:
            filtered_hz = []
            for d in keep:
                if d["label"] == "hazelnut_crack":
                    if any(iou(d["box"], h_box["box"]) > 0.45 for h_box in holes):
                        continue
                    def _cut_beats(c_box):
                        cx1, cy1, cx2, cy2 = c_box["box"]
                        cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)
                        c_asp = max(cw, ch) / min(cw, ch)
                        # ตรวจสอบทั้ง IoU และสัดส่วนการซ้อนทับในกรอบเล็ก (containment)
                        dx1, dy1, dx2, dy2 = d["box"]
                        iw = max(0.0, min(dx2, cx2) - max(dx1, cx1))
                        ih = max(0.0, min(dy2, cy2) - max(dy1, cy1))
                        min_a = max(1.0, min((dx2 - dx1) * (dy2 - dy1), cw * ch))
                        ov = max(iou(d["box"], c_box["box"]), (iw * ih) / min_a)
                        return ov > 0.45 and (c_box["score"] > d["score"] or c_asp >= 1.8)
                    if any(_cut_beats(c_box) for c_box in cuts):
                        continue
                elif d["label"] == "hazelnut_cut":
                    # ถ้ากรอบเดียวกันชัดว่าเป็น crack คะแนนสูงกว่าและทรงไม่ยาว ตัด cut ซ้อนทิ้ง
                    cracks = [k for k in keep if k["label"] == "hazelnut_crack"]
                    dx1, dy1, dx2, dy2 = d["box"]
                    dw, dh = max(1.0, dx2 - dx1), max(1.0, dy2 - dy1)
                    d_asp = max(dw, dh) / min(dw, dh)
                    if d_asp < 1.8 and any(iou(d["box"], cr["box"]) > 0.45 and cr["score"] > d["score"] for cr in cracks):
                        continue
                filtered_hz.append(d)
            keep = filtered_hz

    # ลดกรอบซ้ำข้ามคลาสบนน็อตโลหะ: หากจุดเดียวกันเป็นขางอหรือสีเปื้อนแล้ว ไม่ทักซ้ำเป็นรอยขีดข่วน
    if is_metal_nut and not nut_flipped:
        strong_mn = [d for d in keep if d["label"] in ("metal_nut_bent", "metal_nut_color")]
        if strong_mn:
            keep = [
                d for d in keep
                if not (d["label"] == "metal_nut_scratch" and any(iou(d["box"], s["box"]) > 0.35 for s in strong_mn))
            ]

    if is_bottle and any(d["label"] in ("bottle_broken_large", "bottle_contamination") for d in keep):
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


DRAW_COLORS = {
    "bottle_broken_large":  (255, 90, 70),
    "bottle_broken_small":  (255, 165, 50),
    "bottle_contamination": (195, 110, 255),
    "hazelnut_crack":       (255, 120, 55),
    "hazelnut_cut":         (0, 220, 195),
    "hazelnut_hole":        (240, 240, 255),
    "hazelnut_print":       (150, 165, 255),
    "metal_nut_bent":       (255, 80, 155),
    "metal_nut_color":      (55, 200, 255),
    "metal_nut_flip":       (255, 215, 45),
    "metal_nut_scratch":    (120, 245, 120),
}


def my_draw(image, found, answers):
    """วาดผลลัพธ์สไตล์เครื่อง QC โรงงาน (OK/NG badge + ป้ายชื่อ + แถบสรุปด้านล่าง)
    found : กรอบที่เก็บไว้    answers : คำตอบ (มีเฉพาะชุดฝึก)
    """
    img = image.copy()
    h, w = img.shape[:2]
    t = max(2, h // 300)
    F = cv2.FONT_HERSHEY_SIMPLEX

    # 1) กรอบเฉลย (ชุดฝึก): เส้นขาวบาง + เส้นเขียว
    for a in answers:
        x1, y1, x2, y2 = map(int, a["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), t + 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 200, 120), t)

    # 2) กรอบที่ OWLv2 + my_filter คัดไว้ พร้อมป้ายชื่อและคะแนน
    for d in found:
        x1, y1, x2, y2 = map(int, d["box"])
        color = DRAW_COLORS.get(d["label"], (255, 140, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t + 1)
        short_lbl = d["label"].replace("bottle_", "").replace("hazelnut_", "").replace("metal_nut_", "")
        text = f'{short_lbl} {d["score"]:.2f}'
        fs = max(0.55, t / 3.2)
        (tw, th), _ = cv2.getTextSize(text, F, fs, 2)
        ty = max(th + 10, y1)
        tx = min(max(0, x1), max(0, w - tw - 10))
        cv2.rectangle(img, (tx, ty - th - 10), (tx + tw + 10, ty), color, -1)
        cv2.putText(img, text, (tx + 5, ty - 5), F, fs, (15, 15, 15), 2, cv2.LINE_AA)

    # 3) ไฟสถานะ OK / NG มุมขวาบน
    ok = len(found) == 0
    badge_color = (40, 195, 95) if ok else (225, 45, 45)
    r = max(22, w // 18)
    c = (w - r - 14, r + 14)
    cv2.circle(img, c, r + 4, (255, 255, 255), -1)
    cv2.circle(img, c, r, badge_color, -1)
    btxt = "OK" if ok else "NG"
    bfs = r / 28.0
    (btw, bth), _ = cv2.getTextSize(btxt, F, bfs, 3)
    cv2.putText(img, btxt, (c[0] - btw // 2, c[1] + bth // 2),
                F, bfs, (255, 255, 255), 3, cv2.LINE_AA)

    # 4) แถบสรุปผลด้านล่าง
    bar = max(36, h // 15)
    cv2.rectangle(img, (0, h - bar), (w, h), (22, 22, 26), -1)
    if ok:
        summary = "QC PASS | 0 defects"
        scolor = (80, 220, 120)
    else:
        names = sorted({d["label"].replace("bottle_", "").replace("hazelnut_", "").replace("metal_nut_", "") for d in found})
        summary = f"QC REJECT | {len(found)} defect(s): " + ", ".join(names)
        scolor = (255, 210, 70)
    cv2.putText(img, summary, (14, h - bar // 3), F, max(0.55, bar / 52.0), scolor, 2, cv2.LINE_AA)
    return img
