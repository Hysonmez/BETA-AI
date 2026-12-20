import re

provinceCodes = set(range(1, 82))
trLetters = set("ABCDEFGHIJKLMNOPRSTUVYZ")
trPlatePattern = r"^(0[1-9]|[1-7][0-9]|8[01])([A-Z][0-9]{4,5}|[A-Z]{2}[0-9]{3,4}|[A-Z]{3}[0-9]{2,3})$"
trPlateRe = re.compile(trPlatePattern)
splitRe = re.compile(r"^(\d{2})([A-Z]{1,3})(\d{2,5})$")
letterToDigit = {"O": "0", "I": "1", "Z": "2", "S": "5", "G": "6", "B": "8", "D": "0", "L": "1", "T": "7", "Q": "0"}
digitToLetter = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
fuzzyProvinceMap = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "T": "1", "Z": "2", "E": "3", "A": "4",
                    "S": "5", "G": "6", "B": "8"}
symbolMap = {"|": "1", "!": "1", "/": "1", "$": "S", "@": "A", "&": "8"}


def isValidTrPlate(text):
    text = text or ""
    return bool(trPlateRe.match(text)) and all(c in trLetters for c in text[2:] if c.isalpha())


def formatPlate(text):
    p = (text or "").upper().strip()
    m = splitRe.match(p)
    return f"{m.group(1)} {m.group(2)} {m.group(3)}" if m else p


def levenshtein(a, b):
    if len(a) < len(b): a, b = b, a
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(prev[j] if ca == cb else 1 + min(prev[j], prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def fuzzyProvince(two):
    if len(two) != 2: return ""
    digits = "".join(c if c.isdigit() else fuzzyProvinceMap.get(c, "?") for c in two)
    return digits if digits.isdigit() and int(digits) in provinceCodes else ""


def splits(rest):
    for nLetters in range(1, min(4, len(rest))):
        letters, digits = rest[:nLetters], rest[nLetters:]
        if (nLetters == 1 and 4 <= len(digits) <= 5) or (nLetters == 2 and 3 <= len(digits) <= 4) \
                or (nLetters == 3 and 2 <= len(digits) <= 3):
            yield letters, digits


def fixPart(part, table, wantAlpha):
    out, fixes = "", 0
    for c in part:
        if c.isalpha() == wantAlpha:
            out += c
            continue
        sub = table.get(c, "")
        if not sub: return None, 0
        out += sub
        fixes += 1
    return out, fixes


def cleanRead(raw):
    text = (raw or "").upper().strip()
    for k, v in symbolMap.items(): text = text.replace(k, v)
    return re.sub(r"[^A-Z0-9]", "", text)


def normalizeTr(raw, conf, strictTr=True, maxFixes=4):
    text = cleanRead(raw)
    if not 5 <= len(text) <= 9: return "", 0.0
    head = "".join(letterToDigit.get(c, c) if c.isalpha() else c for c in text[:2])
    candidates = [head] + [p for p in (fuzzyProvince(text[:2]),) if p and p != head]
    best, bestFixes, bestFuzzy = None, 999, False
    for province in candidates:
        if not province.isdigit() or int(province) not in provinceCodes: continue
        for letters, digits in splits(text[2:]):
            fixedLetters, letterFixes = fixPart(letters, digitToLetter, True)
            fixedDigits, digitFixes = fixPart(digits, letterToDigit, False)
            if fixedLetters is None or fixedDigits is None: continue
            candidate = province + fixedLetters + fixedDigits
            fuzzy = province != head
            fixes = letterFixes + digitFixes + (3 if fuzzy else 0)
            if isValidTrPlate(candidate) and fixes < bestFixes:
                best, bestFixes, bestFuzzy = candidate, fixes, fuzzy
    if best is not None and bestFixes <= maxFixes:
        return best, conf * max(1 - bestFixes * 0.08, 0.35 if bestFuzzy else 0.40)
    if strictTr: return "", 0.0
    lenient = 5 <= len(text) <= 9 and any(c.isdigit() for c in text) and any(c.isalpha() for c in text)
    return (text, conf * 0.85) if lenient else ("", 0.0)
