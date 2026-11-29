import numpy as np
import cv2

# เกณฑ์ความมั่นใจของแต่ละแบบ (0 ถึง 1) — กรอบที่คะแนนต่ำกว่านี้ถูกตัดทิ้ง
THRESHOLD = {
    "bottle_broken_large":  0.28,
    "bottle_broken_small":  0.015,
    "bottle_contamination": 0.035,
    "hazelnut_crack":       0.042,
    "hazelnut_cut":         0.10,
    "hazelnut_hole":        0.06,
    "hazelnut_print":       0.005,
    "metal_nut_bent":       0.11,
    "metal_nut_color":      0.06,
    "metal_nut_flip":       0.01,
    "metal_nut_scratch":    0.032,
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
    "metal_nut_scratch":    (0.015,  0.28),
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


def _containment(a, b):
    """สัดส่วนพื้นที่ทับซ้อนเทียบกับกรอบที่เล็กกว่า (0 ถึง 1)"""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return (iw * ih) / min(aa, ba)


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

    # ใช้จุดศูนย์กลางของ "รูกลมตรงกลางน็อต" เป็นแกนหมุน C4 เพราะรูกลางไม่เบี้ยวแม้ขาน็อตด้านนอกจะงอหนัก!
    hole_mask = ((filled > 0) & (mask == 0)).astype(np.uint8)
    hc, _ = cv2.findContours(hole_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if hc:
        best_h = max(hc, key=cv2.contourArea)
        if cv2.contourArea(best_h) > 0.01 * h * w:
            M_h = cv2.moments(best_h)
            if M_h["m00"] > 0:
                cx = float(M_h["m10"] / M_h["m00"])
                cy = float(M_h["m01"] / M_h["m00"])
                dist = np.hypot(yy - cy, xx - cx) / min(h, w)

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

    # C4 4-fold rotational self-symmetry (90/180/270 deg around inner hole center):
    # Use mean across 4 rotations (>= 0.45) instead of median > 0.5 so BOTH 1-bent-prong (0.75)
    # AND 2-bent-prong (0.50) nuts are detected without tie-break erasure!
    m_f = filled.astype(np.float32)
    rot_m = [m_f]
    for ang in (90, 180, 270):
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot_m.append(cv2.warpAffine(m_f, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0))
    mean_m = np.mean(np.stack(rot_m, axis=0), axis=0)
    shape_asym = np.abs(m_f - mean_m) >= 0.45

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
    """Rotation- & flip-invariant SO(2) polar circular symmetry & optical core analysis.
    1) Strict inner core (rn < 0.32) isolates liquid/debris contamination from broken glass rims.
    2) Polar p90 circular symmetry along glass rim [0.40..0.74] and inner lip [0.34..0.56]
       catches both large shattered rims and thin/matte small chips & wall filaments while
       staying flat on all intact bottles (bottle_ok: max_p90 <= 39.9, in_p90 <= 19.1).
    3) Pixel-level symmetry residual map `sym_err` ranks verbatim OWLv2 boxes by true
       physical alignment with the anomalous pixels.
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

    # 1) Strict inner core (rn < 0.32) for core contamination (liquid/haze/floating debris)
    core = rn < 0.32
    hole = rn < 0.41
    rim_glint = (rn >= 0.38) & (rn <= 0.78) & (gray > 175)

    cg = gray[core].astype(np.float32)
    c_std = float(cg.std()) if cg.size else 0.0
    c_mean = float(cg.mean()) if cg.size else 0.0
    c_p99 = float(np.percentile(cg, 99)) if cg.size else 0.0
    c_rb = float((image[:, :, 0].astype(np.float32) - image[:, :, 2].astype(np.float32))[core].mean()) if cg.size else 0.0
    # Clear core contamination (well above bottle_ok max: std<=5.0, mn<=40.5, p99<=54, RB<=-8.5)
    core_contam = (c_std >= 6.8) or (c_mean >= 46.0) or (c_p99 >= 65.0) or (c_rb >= 10.0)

    # 2) Denoised polar SO(2) circular symmetry (72 angles)
    g_med = cv2.medianBlur(gray, 5).astype(np.float32)
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)

    radii_rim = np.linspace(0.40, 0.74, 30) * rad
    py = np.clip(np.round(cy + np.outer(radii_rim, np.sin(angles))).astype(int), 0, h - 1)
    px = np.clip(np.round(cx + np.outer(radii_rim, np.cos(angles))).astype(int), 0, w - 1)
    polar = g_med[py, px]
    diff = np.abs(polar - np.median(polar, axis=1, keepdims=True))
    dev_mean = diff.mean(axis=0)
    dev_p90 = np.percentile(diff, 90, axis=0)
    max_p90 = float(dev_p90.max())
    n_mean12 = int((dev_mean > 12.0).sum())
    n_p90_35 = int((dev_p90 > 35.0).sum())

    radii_in = np.linspace(0.34, 0.56, 24) * rad
    py_in = np.clip(np.round(cy + np.outer(radii_in, np.sin(angles))).astype(int), 0, h - 1)
    px_in = np.clip(np.round(cx + np.outer(radii_in, np.cos(angles))).astype(int), 0, w - 1)
    polar_in = g_med[py_in, px_in]
    diff_in = np.abs(polar_in - np.median(polar_in, axis=1, keepdims=True))
    in_p90 = np.percentile(diff_in, 90, axis=0)
    max_in_p90 = float(in_p90.max())

    # 3) Pixel-level SO(2) symmetry residual inside bottle interior (rn < 0.65)
    n_bins = 70
    r_idx = np.clip((rn * 100.0).astype(np.int32), 0, n_bins)
    med_g = np.zeros(n_bins + 1, dtype=np.float32)
    for b in range(n_bins):
        m = (r_idx == b)
        if m.any():
            med_g[b] = np.median(g_med[m])
    sym_inner = np.abs(g_med - med_g[r_idx])
    sym_inner[rn >= 0.65] = 0.0

    # Any non-OK circular symmetry anomaly (bottle_ok max: max_p90<=39.9, max_in_p90<=19.1, n_mean12<=3)
    any_rim_anom = (max_in_p90 >= 19.3) or (max_p90 >= 41.0)
    # Severe shattered glass rim (distinguishes broken_large even if glass dust falls into hole)
    severe_rim = (max_p90 >= 65.0) and (n_mean12 >= 5) and (n_p90_35 >= 3)

    return {
        "cx": cx, "cy": cy, "rad": rad,
        "hole": hole, "core": core, "rim_glint": rim_glint,
        "sym_inner": sym_inner,
        "core_contam": core_contam,
        "any_rim_anom": any_rim_anom,
        "severe_rim": severe_rim,
        "max_p90": max_p90,
        "max_in_p90": max_in_p90,
        "dev_p90": dev_p90,
        "in_p90": in_p90,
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

    # สำหรับเฮเซลนัท: รวบรวมกรอบรูเจาะขนาดเล็กคะแนนสูง (tight inner pit) เพื่อตรวจจับรูเจาะที่มีรอยร้าวแผ่รอบรู
    hz_tight_holes = []
    if is_hazelnut:
        for d in detections:
            if d["label"] == "hazelnut_hole" and d["score"] >= 0.36:
                hx1, hy1, hx2, hy2 = d["box"]
                hsz = (hx2 - hx1) * (hy2 - hy1) / (w * h)
                if 0.001 <= hsz <= 0.05:
                    hz_tight_holes.append(d)

    keep = []
    print_cands = []
    hole_direct = []
    hole_outer = []
    contam_cands = []
    bs_cands = []
    bl_cands = []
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
            if br < 0.32 or sh_px < 1200 or (sh_px / area) < 0.13:
                continue
        elif lbl == "metal_nut_scratch" and nut is not None:
            bcx, bcy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
            br = float(np.hypot(bcx - nut["cx"], bcy - nut["cy"]) / min(h, w))
            fg_ov = float(nut["nut_mask"][iy1:iy2, ix1:ix2].sum()) / area
            if br < 0.12 or fg_ov < 0.20:
                continue
            fg_in = nut["eroded_fg"][iy1:iy2, ix1:ix2]
            fg_cnt = int(fg_in.sum())
            if fg_cnt < 50:
                continue
            scr_fr = float(nut["scraped_mask"][iy1:iy2, ix1:ix2].sum()) / fg_cnt
            gr_drop = nut["med_gr"] - float(np.percentile(nut["gr_tint"][iy1:iy2, ix1:ix2][fg_in], 15))
            sat_drop = nut["med_sat"] - float(np.percentile(nut["sat"][iy1:iy2, ix1:ix2][fg_in], 15))
            # เส้นโค้งหลักฐานแบบขั้นบันได (คะแนน OWLv2 สูงใช้หลักฐานผิวเคลือบหลุดปกติ คะแนนต่ำต้องเห็นเนื้อเหล็กหลุดชัดมาก)
            if d["score"] >= 0.072:
                if scr_fr < 0.04 or gr_drop < 4.0 or sat_drop < 11.0:
                    continue
            elif d["score"] >= 0.055:
                if scr_fr < 0.08 or gr_drop < 5.5 or sat_drop < 10.5:
                    continue
            elif d["score"] >= 0.042:
                if scr_fr < 0.11 or gr_drop < 7.5 or sat_drop < 13.0:
                    continue
            else:
                if scr_fr < 0.30 or gr_drop < 9.0 or sat_drop < 15.0:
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
                # รอยบาก/รอยตัด: คมชัด เผยเนื้อในเปลือกสว่าง ไม่ใช่หลุมดำ (dfrac<=0.03)
                # และมีทิศทางเส้นชัดเจนตาม 2D Structure Tensor Coherence (แยกออกจากขั้วเมล็ดหยาบ/รูกลม)
                if dfrac > 0.03 or size > 0.23:
                    continue
                cgx = hz["gx"][iy1:iy2, ix1:ix2]
                cgy = hz["gy"][iy1:iy2, ix1:ix2]
                jxx = float((cgx * cgx).mean())
                jyy = float((cgy * cgy).mean())
                jxy = float((cgx * cgy).mean())
                coherence = float(np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-6))
                if d["score"] >= 0.35:
                    if g95 < 38.0 or coherence < 0.235:
                        continue
                elif d["score"] >= 0.16:
                    if g95 < 58.0 or coherence < 0.235:
                        continue
                else:
                    # คะแนนปานกลาง (0.10-0.16): ต้องเป็นรอยกรีดคมและมีทิศทางเส้นชัดเจนมาก
                    if g95 < 120.0 or coherence < 0.40:
                        continue
            elif lbl == "hazelnut_hole":
                # รูเจาะ: Donut contrast (ขอบรอบกรอบสว่างกว่าหลุมกลางกรอบชัดเจน bMed - cMin >= 42)
                # และเป็นลักษณะกลม/ไม่เป็นเส้นตรง (Structure Tensor coherence <= 0.28)
                cy1, cy2 = iy1 + bh // 4, max(iy1 + bh // 4 + 1, iy2 - bh // 4)
                cx1, cx2 = ix1 + bw // 4, max(ix1 + bw // 4 + 1, ix2 - bw // 4)
                c_min = int(gray[cy1:cy2, cx1:cx2].min())
                bmask_box = np.ones((bh, bw), dtype=bool)
                if bh >= 5 and bw >= 5:
                    bmask_box[bh // 5:bh - bh // 5, bw // 5:bw - bw // 5] = False
                b_med = float(np.median(gray[iy1:iy2, ix1:ix2][bmask_box]))
                donut = b_med - c_min

                cgx = hz["gx"][iy1:iy2, ix1:ix2]
                cgy = hz["gy"][iy1:iy2, ix1:ix2]
                jxx = float((cgx * cgx).mean())
                jyy = float((cgy * cgy).mean())
                jxy = float((cgx * cgy).mean())
                coherence = float(np.hypot(jxx - jyy, 2.0 * jxy) / (jxx + jyy + 1e-6))

                if coherence > 0.28 or g95 < 50.0 or donut < 42.0:
                    continue
                is_pinhole = (size < 0.005) and (g95 >= 150.0) and (donut >= 80.0)
                if d["score"] >= 0.36:
                    if aspect <= 1.65 and (is_pinhole or (dpx >= 400 and min_in <= 26)):
                        hole_direct.append((d["score"], d))
                elif 0.05 <= size <= 0.18 and dpx >= 400 and min_in <= 26 and aspect <= 2.5:
                    # กรอบใหญ่ที่ครอบรูเจาะ + รอยร้าวรอบรู: ต้องมีกรอบรูเจาะแน่นคะแนนสูงซ้อนอยู่ข้างใน >= 70%
                    has_inner = False
                    for hd in hz_tight_holes:
                        hx1, hy1, hx2, hy2 = hd["box"]
                        h_area = max(1.0, (hx2 - hx1) * (hy2 - hy1))
                        iw = max(0.0, min(x2, hx2) - max(x1, hx1))
                        ih = max(0.0, min(y2, hy2) - max(y1, hy1))
                        if (iw * ih) / h_area >= 0.70 and h_area < 0.55 * area:
                            # ต้องมั่นใจว่ากรอบรูด้านในมีลักษณะรูเจาะจริง (ไม่ใช่ crack ที่ dpx ต่ำ)
                            hix1, hiy1 = max(0, int(round(hx1))), max(0, int(round(hy1)))
                            hix2, hiy2 = min(w, int(round(hx2))), min(h, int(round(hy2)))
                            if int(hz["dark_in"][hiy1:hiy2, hix1:hix2].sum()) >= 80:
                                has_inner = True
                                break
                    if has_inner:
                        hole_outer.append((d["score"], d))
                continue
            elif lbl == "hazelnut_crack":
                # เปลือกแตก: อยู่บนตัวเมล็ด (nov สูง) มีขอบรอยแตกคมชัดและเงาแตกลึก (ตัดเปลือกเรียบปกติ)
                if nov < 0.88 or g95 < 54.0 or gmn < 16.0 or min_in > 26 or aspect > 1.85:
                    continue
        elif is_bottle and bot is not None:
            bcx, bcy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
            brn = float(np.hypot(bcx - bot["cx"], bcy - bot["cy"]) / (bot["rad"] + 1e-6))
            glint_px = int(bot["rim_glint"][iy1:iy2, ix1:ix2].sum())
            in_hole = bot["hole"][iy1:iy2, ix1:ix2]
            hole_ov = float(in_hole.sum()) / area
            box_hole_p99 = float(np.percentile(gray[iy1:iy2, ix1:ix2][in_hole], 99)) if in_hole.sum() > 20 else 0.0
            sym_p95 = float(np.percentile(bot["sym_inner"][iy1:iy2, ix1:ix2], 95))
            ang_idx = int(round((np.arctan2(bcy - bot["cy"], bcx - bot["cx"]) % (2 * np.pi)) / (2 * np.pi) * 72)) % 72
            local_p90 = max(float(bot["dev_p90"][(ang_idx + k) % 72]) for k in (-2, -1, 0, 1, 2))
            local_in90 = max(float(bot["in_p90"][(ang_idx + k) % 72]) for k in (-2, -1, 0, 1, 2))

            if lbl == "bottle_broken_large":
                # ปากแตกใหญ่: ความไม่สมมาตรรุนแรง (max_p90>=65, nM12>=5, nP35>=3) + คะแนนนำ localized broken_small ชัดเจน
                if not bot["severe_rim"] or glint_px < 100 or (d["score"] - bs_local_max) < 0.18:
                    continue
                bl_cands.append((d["score"], d))
                continue
            elif lbl == "bottle_contamination":
                # สิ่งปนเปื้อนในขวด: (1) ช่องกลางขวดขุ่น/เปลี่ยนสีชัดเจน หรือ (2) วัตถุแปลกปลอม/เส้นใยบนผนังด้านใน (ไม่แตกใหญ่)
                is_core_c = bot["core_contam"] and (hole_ov >= 0.10 or box_hole_p99 >= 58.0)
                is_stick_c = (box_hole_p99 >= 58.0) and (sym_p95 >= 40.0)
                is_wall_c = (not bot["severe_rim"]) and bot["any_rim_anom"] and (bot["max_p90"] < 55.0) and (hole_ov >= 0.10) and (brn <= 0.62) and (sym_p95 >= 15.0) and (glint_px < 100) and (d["score"] >= 0.05)
                if is_core_c or is_stick_c or is_wall_c:
                    # จัดอันดับด้วยคะแนน OWLv2 x สัญญาณความไม่สมมาตรภายในกรอบ (เลือกกรอบที่ตรงตัวสิ่งปนเปื้อนที่สุด)
                    rank_val = d["score"] * (10.0 + sym_p95)
                    contam_cands.append((rank_val, d))
                continue
            elif lbl == "bottle_broken_small":
                # ปากขวดบิ่นเล็ก: ตรวจจากสมมาตร p90 บนวงขอบปากขวด/ริมใน (ไม่ถูกเฉลี่ยหายเมื่อบิ่นเล็ก)
                if bot["core_contam"] or not bot["any_rim_anom"]:
                    continue
                if brn < 0.25 or brn > 0.78:
                    continue
                if glint_px < 60 and local_p90 < 30.0 and local_in90 < 19.3:
                    continue
                bs_cands.append((d["score"], ang_idx, d))
                continue
        keep.append(d)

    # รวมผลของหมวดขวดอย่างมีลำดับชั้นตามฟิสิกส์ (ไม่ซ้อนทับกันมั่ว)
    if is_bottle:
        if bl_cands:
            bl_cands.sort(key=lambda x: x[0], reverse=True)
            keep.append(bl_cands[0][1])
        elif contam_cands:
            contam_cands.sort(key=lambda x: x[0], reverse=True)
            keep.append(contam_cands[0][1])
        elif bs_cands:
            bs_cands.sort(key=lambda x: x[0], reverse=True)
            keep.append(bs_cands[0][2])

    if print_cands:
        print_cands.sort(key=lambda x: x[0], reverse=True)
        # หากมีหมึกพิมพ์สีขาวชัดเจน เก็บเฉพาะกรอบหมึกพิมพ์ (ไม่ให้ทักรอยขาวเป็นรอยตัด/แตกซ้ำ)
        keep = [print_cands[0][1]]

    # สำหรับรูเจาะเฮเซลนัท: หากมีรูเจาะชัด ถ้ามีกรอบนอกครอบรู+รอยร้าวรอบรู (เมื่อรูเจาะหลัก score < 0.55) ให้ใช้กรอบครอบนั้น
    if is_hazelnut and not print_cands:
        chosen_hole = None
        best_direct_sc = max((x[0] for x in hole_direct), default=0.0)
        if hole_direct and best_direct_sc >= 0.55:
            hole_direct.sort(key=lambda x: x[0], reverse=True)
            chosen_hole = hole_direct[0][1]
        elif hole_outer:
            hole_outer.sort(key=lambda x: x[0], reverse=True)
            chosen_hole = hole_outer[0][1]
        elif hole_direct:
            hole_direct.sort(key=lambda x: x[0], reverse=True)
            chosen_hole = hole_direct[0][1]
        if chosen_hole is not None:
            keep.append(chosen_hole)

    # ลดกรอบซ้ำข้ามคลาสบนเฮเซลนัทอย่างสมเหตุสมผลตามขนาดและคะแนน
    if is_hazelnut and not print_cands:
        holes = [d for d in keep if d["label"] == "hazelnut_hole"]
        cuts = [d for d in keep if d["label"] == "hazelnut_cut"]
        cracks = [d for d in keep if d["label"] == "hazelnut_crack"]
        filtered_hz = []
        for d in keep:
            da = max(1.0, (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))
            if d["label"] == "hazelnut_crack":
                if any(max(iou(d["box"], h_box["box"]), _containment(d["box"], h_box["box"])) > 0.45 for h_box in holes):
                    continue
                def _cut_beats(c_box):
                    cx1, cy1, cx2, cy2 = c_box["box"]
                    cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)
                    ca = cw * ch
                    c_asp = max(cw, ch) / min(cw, ch)
                    # กรอบ cut จิ๋ว (< 40% ของ crack) ห้ามไปลบกรอบ crack ใหญ่กว่าทิ้ง!
                    if ca < 0.40 * da and iou(d["box"], c_box["box"]) < 0.45:
                        return False
                    ov = max(iou(d["box"], c_box["box"]), _containment(d["box"], c_box["box"]))
                    return ov > 0.45 and (c_box["score"] > d["score"] or c_asp >= 1.8)
                if any(_cut_beats(c_box) for c_box in cuts):
                    continue
            elif d["label"] == "hazelnut_cut":
                # ถ้าซ้อนกับรูเจาะที่ตรวจพบแล้ว ให้ตัด cut ซ้อนทิ้ง
                if any(max(iou(d["box"], h_box["box"]), _containment(d["box"], h_box["box"])) > 0.45 for h_box in holes):
                    continue
                # ถ้ากรอบ cut จิ๋วซ้อนอยู่ในกรอบ crack ใหญ่คะแนนสูงกว่า ให้ตัดออก
                if any(_containment(d["box"], cr["box"]) > 0.60 and da < 0.25 * max(1.0, (cr["box"][2] - cr["box"][0]) * (cr["box"][3] - cr["box"][1])) and cr["score"] > d["score"] for cr in cracks):
                    continue
                dx1, dy1, dx2, dy2 = d["box"]
                dw, dh = max(1.0, dx2 - dx1), max(1.0, dy2 - dy1)
                d_asp = max(dw, dh) / min(dw, dh)
                if d_asp < 1.8 and any(iou(d["box"], cr["box"]) > 0.45 and cr["score"] > d["score"] for cr in cracks):
                    continue
            filtered_hz.append(d)
        keep = filtered_hz

        # ลดกรอบซ้ำแบบซ้อนกันภายในคลาส hazelnut_cut เอง (เช่น กรอบย่อยซ้อนอยู่ในกรอบรอยตัดเต็ม)
        cut_list = [d for d in keep if d["label"] == "hazelnut_cut"]
        if len(cut_list) > 1:
            non_cut = [d for d in keep if d["label"] != "hazelnut_cut"]
            # เรียงกรอบใหญ่ก่อนถ้าซ้อนกัน >= 70% เพื่อไม่ให้กรอบเศษย่อยมาแย่งกรอบรอยตัดเต็ม
            cut_dedup = []
            for d in sorted(cut_list, key=lambda x: (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1]), reverse=True):
                if any(_containment(d["box"], k["box"]) >= 0.70 for k in cut_dedup):
                    continue
                cut_dedup.append(d)
            keep = non_cut + cut_dedup

    # ลดกรอบซ้ำข้ามคลาสบนน็อตโลหะ: หากจุดเดียวกันเป็นขางอหรือสีเปื้อนแล้ว ไม่ทักซ้ำเป็นรอยขีดข่วน
    if is_metal_nut and not nut_flipped:
        # หากภาพนี้มีรอยขีดข่วนคะแนนสูงมาก (>=0.135) อยู่แล้ว ให้ตัดขางอคะแนนต่ำ (<0.13) ที่ไปทักขอบรอยขีดทิ้ง
        max_sc_score = max((d["score"] for d in keep if d["label"] == "metal_nut_scratch"), default=0.0)
        if max_sc_score >= 0.135:
            keep = [d for d in keep if not (d["label"] == "metal_nut_bent" and d["score"] < 0.13)]

        # ถ้ามีขางอ > 1 กรอบ กรอบที่ 2 ต้องอยู่คนละขา (ห่างกัน >= 45 องศา) และมีสมมาตร C4 พังชัดเจน (shPx >= 1000)
        bents = [d for d in keep if d["label"] == "metal_nut_bent"]
        if len(bents) > 1 and nut is not None:
            bents.sort(key=lambda d: d["score"], reverse=True)
            b0 = bents[0]["box"]
            ang0 = float(np.degrees(np.arctan2((b0[1] + b0[3]) / 2.0 - nut["cy"], (b0[0] + b0[2]) / 2.0 - nut["cx"])) % 360.0)
            valid_bents = [bents[0]]
            for d in bents[1:]:
                bx1, by1, bx2, by2 = [int(round(v)) for v in d["box"]]
                ang_d = float(np.degrees(np.arctan2((by1 + by2) / 2.0 - nut["cy"], (bx1 + bx2) / 2.0 - nut["cx"])) % 360.0)
                ang_sep = min(abs(ang_d - ang0), 360.0 - abs(ang_d - ang0))
                sh2 = int(nut["shape_asym"][max(0, by1):min(h, by2), max(0, bx1):min(w, bx2)].sum())
                if ang_sep >= 45.0 and sh2 >= 1000:
                    valid_bents.append(d)
            keep = [d for d in keep if d["label"] != "metal_nut_bent"] + valid_bents

        strong_mn = [d for d in keep if d["label"] in ("metal_nut_bent", "metal_nut_color")]
        if strong_mn:
            keep = [
                d for d in keep
                if not (d["label"] == "metal_nut_scratch" and any(iou(d["box"], s["box"]) > 0.35 for s in strong_mn))
            ]

        # ลดกรอบซ้ำซ้อนภายใน metal_nut_scratch แบบ 2 ขั้น:
        # ขั้น 1: ตัดกรอบรวมร่างขนาดใหญ่มาก (> 0.18) ที่ครอบทับกรอบรอยขีดย่อย >= 70%
        # ขั้น 2: ตัดกรอบย่อยคะแนนต่ำมาก (< 0.65x) ที่ซ้อนอยู่ในกรอบรอยขีดหลัก >= 70%
        sc_list = [d for d in keep if d["label"] == "metal_nut_scratch"]
        if len(sc_list) > 1:
            non_sc = [d for d in keep if d["label"] != "metal_nut_scratch"]
            drop1 = set()
            for i_a, a in enumerate(sc_list):
                aa = max(1.0, (a["box"][2] - a["box"][0]) * (a["box"][3] - a["box"][1]))
                if aa / (w * h) > 0.18:
                    for i_b, b in enumerate(sc_list):
                        if i_a == i_b:
                            continue
                        ba = max(1.0, (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
                        if ba < 0.55 * aa and _containment(a["box"], b["box"]) >= 0.70:
                            drop1.add(i_a)
                            break
            sc_mid = [d for idx_s, d in enumerate(sc_list) if idx_s not in drop1]
            drop2 = set()
            for i_a, a in enumerate(sc_mid):
                aa = max(1.0, (a["box"][2] - a["box"][0]) * (a["box"][3] - a["box"][1]))
                for i_b, b in enumerate(sc_mid):
                    if i_a == i_b:
                        continue
                    ba = max(1.0, (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
                    if aa < 0.55 * ba and a["score"] < b["score"] * 0.65 and _containment(a["box"], b["box"]) >= 0.70:
                        drop2.add(i_a)
                        break
            sc_dedup = [d for idx_s, d in enumerate(sc_mid) if idx_s not in drop2]
            keep = non_sc + sc_dedup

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
