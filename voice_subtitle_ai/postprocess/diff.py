import difflib
from typing import Any


def compute_word_diff_tokens(raw_text: str, edited_text: str) -> list[dict[str, str]]:
    """원본(raw)과 교정본(edited) 사이의 단어 단위 Diff 토큰 목록을 반환한다."""
    raw_words = str(raw_text or "").split()
    edit_words = str(edited_text or "").split()
    matcher = difflib.SequenceMatcher(a=raw_words, b=edit_words, autojunk=False)
    tokens: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            tokens.append({"op": "equal", "text": " ".join(edit_words[j1:j2])})
        elif tag == "replace":
            tokens.append({"op": "delete", "text": " ".join(raw_words[i1:i2])})
            tokens.append({"op": "insert", "text": " ".join(edit_words[j1:j2])})
        elif tag == "delete":
            tokens.append({"op": "delete", "text": " ".join(raw_words[i1:i2])})
        elif tag == "insert":
            tokens.append({"op": "insert", "text": " ".join(edit_words[j1:j2])})
    return [t for t in tokens if t["text"]]


def extract_word_pair_candidate(before_text: str, after_text: str) -> tuple[str, str] | None:
    """인라인 수정 전/후 문장에서 바뀐 단어 쌍(오인식, 교정)을 추출해 사전 학습 토스트에 넘긴다."""
    old_words = str(before_text or "").strip().split()
    new_words = str(after_text or "").strip().split()
    if not old_words or not new_words:
        return None
    matcher = difflib.SequenceMatcher(a=old_words, b=new_words, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            w_part = " ".join(old_words[i1:i2]).strip(".,?!\"'()[]")
            r_part = " ".join(new_words[j1:j2]).strip(".,?!\"'()[]")
            if w_part and r_part and w_part != r_part and len(w_part) <= 30 and len(r_part) <= 30:
                return w_part, r_part
    return None


def compute_recording_diff(segments: list[dict[str, Any]], only_changed: bool = False) -> dict[str, Any]:
    items = []
    changed_count = 0
    for seg in segments:
        raw_t = str(seg.get("raw_text") or "")
        edit_t = str(seg.get("edited_text") or "")
        changed = raw_t != edit_t
        if changed:
            changed_count += 1
        if only_changed and not changed:
            continue
        items.append(
            {
                "id": seg["id"],
                "seq_index": seg["seq_index"],
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
                "speaker_label": seg.get("speaker_label", ""),
                "raw_text": raw_t,
                "edited_text": edit_t,
                "edit_source": seg.get("edit_source", "stt"),
                "changed": changed,
                "tokens": compute_word_diff_tokens(raw_t, edit_t) if changed else [{"op": "equal", "text": edit_t}],
            }
        )
    return {
        "totalSegments": len(segments),
        "changedSegments": changed_count,
        "items": items,
    }
