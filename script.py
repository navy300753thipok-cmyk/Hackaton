import numpy as np
import cv2

# เกณฑ์ความมั่นใจของแต่ละแบบ (0 ถึง 1) — กรอบที่คะแนนต่ำกว่านี้ถูกตัดทิ้ง
THRESHOLD = {
    "bottle_broken_large":  0.03,
    "bottle_broken_small":  0.03,
    "bottle_contamination": 0.03,
    "hazelnut_crack":       0.03,
    "hazelnut_cut":         0.03,
    "hazelnut_hole":        0.03,
    "hazelnut_print":       0.03,
    "metal_nut_bent":       0.03,
    "metal_nut_color":      0.03,
    "metal_nut_flip":       0.03,
    "metal_nut_scratch":    0.03,
}


# ตัวเลขสำหรับ my_filter — ลองปรับแล้วกด Run ดูว่าคะแนนขึ้นหรือลง
MIN_SIZE = 0.001    # กรอบเล็กกว่านี้ ตัดทิ้ง (สัดส่วนของพื้นที่ภาพ 0 ถึง 1)
MAX_SIZE = 0.9      # กรอบใหญ่กว่านี้ ตัดทิ้ง (ยกเว้นน็อตคว่ำ)
MAX_BOXES = 10      # แต่ละภาพเก็บไม่เกินกี่กรอบ (คะแนนสูงก่อน)
OVERLAP = 1.0       # กรอบที่ทับกรอบที่เก็บแล้วเกินนี้ (IoU 0 ถึง 1) ตัดทิ้ง · 1.0 = ปิดไว้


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


def my_filter(image, detections):
    """เลือกกรอบที่จะเก็บไว้ — เรียกทีละภาพ
    image      : ภาพ (numpy RGB  สูง x กว้าง x 3)
    detections : [{"label": "metal_nut_bent", "score": 0.31, "box": [x1, y1, x2, y2]}, ...]
    คืนค่า     : list ของกรอบที่เก็บ (หน้าตาเหมือน detections)
    """
    h, w = image.shape[:2]
    keep = []
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        size = (x2 - x1) * (y2 - y1) / (w * h)       # กรอบนี้ใหญ่แค่ไหน เทียบกับทั้งภาพ

        if d["score"] < THRESHOLD[d["label"]]:       # 1) คะแนนต่ำกว่าเกณฑ์ของแบบนั้น
            continue
        if size < MIN_SIZE:                          # 2) กรอบเล็กจิ๋ว
            continue
        if size > MAX_SIZE and d["label"] != "metal_nut_flip":   # 3) กรอบใหญ่เกือบทั้งภาพ
            continue
        keep.append(d)

    keep.sort(key=lambda d: d["score"], reverse=True)    # 4) คะแนนมากก่อน

    final = []
    for d in keep:                                       # 5) ทับกรอบที่เก็บแล้ว (คนละแบบก็นับ)
        if any(iou(d["box"], k["box"]) > OVERLAP for k in final):
            continue                                     #    แปลว่าเป็นจุดเดิม ตัดทิ้ง
        final.append(d)
    return final[:MAX_BOXES]                             # 6) เก็บแค่ MAX_BOXES กรอบแรก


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
