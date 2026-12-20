import cv2

from plakaoku.plates import formatPlate

green, amber, red, white, black = (80, 220, 60), (40, 190, 250), (60, 60, 235), (255, 255, 255), (0, 0, 0)
font = cv2.FONT_HERSHEY_SIMPLEX


def label(image, text, x, y, colour, scale=0.7):
    (w, h), base = cv2.getTextSize(text, font, scale, 2)
    y = max(h + base + 4, y)
    cv2.rectangle(image, (x, y - h - base - 4), (x + w + 8, y), colour, -1)
    cv2.putText(image, text, (x + 4, y - base - 1), font, scale, black, 2, cv2.LINE_AA)


def hide(image, box, pad=0.12):
    x1, y1, x2, y2 = (int(v) for v in box)
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(image.shape[1], x2 + px), min(image.shape[0], y2 + py)
    if x2 - x1 < 2 or y2 - y1 < 2: return
    small = cv2.resize(image[y1:y2, x1:x2], (6, 3), interpolation=cv2.INTER_AREA)
    image[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def draw(image, tracks, target="", private=False, status="", hidden=()):
    for box in hidden: hide(image, box)
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.box)
        matched = bool(target) and track.plate == target
        if private and not matched:
            hide(image, track.box)
            cv2.rectangle(image, (x1, y1), (x2, y2), white, 1)
            label(image, "gizlendi", x1, y1 - 4, white, 0.55)
            continue
        colour = green if (matched or (track.plate and not target)) else red if (target and track.plate) else amber
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 3 if matched else 2)
        text = formatPlate(track.plate) if track.plate else (f"okunuyor {formatPlate(track.lastRaw)}" if track.lastRaw else f"plaka {track.score:.2f}")
        label(image, ("HEDEF " if matched else "") + text, x1, y1 - 4, colour)
    if status:
        cv2.rectangle(image, (0, 0), (image.shape[1], 34), black, -1)
        cv2.putText(image, status, (10, 24), font, 0.68, white, 2, cv2.LINE_AA)
    return image
