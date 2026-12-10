import re

_CHAR_REPEAT_RE = re.compile(r"([가-힣a-zA-Z0-9])\1{5,}")
_SYLLABLE_REPEAT_RE = re.compile(r"(.{1,4}?)\1{5,}")


def filter_hallucination(text: str) -> tuple[bool, str]:
    """STT 반복 환각(라라라라... 등)을 감지한다. (환각 여부, 정제 텍스트)를 반환한다."""
    clean = str(text or "").strip()
    if not clean:
        return True, ""

    compact = re.sub(r"\s+", "", clean)
    if len(compact) >= 30 and len(set(compact)) <= 4:
        return True, ""

    tokens = clean.split()
    streak = 1
    for idx in range(1, len(tokens)):
        if tokens[idx] == tokens[idx - 1]:
            streak += 1
            if streak >= 5:
                return True, ""
        else:
            streak = 1

    if _SYLLABLE_REPEAT_RE.search(compact):
        # 6회 이상 연속 반복 패턴을 제거하고 유효한 앞부분 대사가 남으면 보존한다.
        trimmed = _CHAR_REPEAT_RE.sub("", _SYLLABLE_REPEAT_RE.sub("", clean)).strip()
        trimmed = re.sub(r"\s{2,}", " ", trimmed).strip()
        if len(re.sub(r"\s+", "", trimmed)) < 2:
            return True, ""
        return True, trimmed

    return False, clean
