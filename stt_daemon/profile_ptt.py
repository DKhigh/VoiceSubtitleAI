import json
import os
import re
from pathlib import Path
from typing import Optional


def get_vocab_file_path() -> Path:
    """비공개 단어 사전(vocab.json) 경로를 반환한다. 내용을 로그에 출력하지 않는다."""
    env_override = os.environ.get("VOICEPTT_VOCAB_FILE", "").strip()
    if env_override:
        return Path(env_override)
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    base_local_dir = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
    return base_local_dir / "VoicePTT" / "vocab.json"


def _default_vocab() -> dict:
    return {"hotwords": {}, "replacements": {}}


def _normalize_vocab(raw_obj: object) -> dict:
    if not isinstance(raw_obj, dict):
        return _default_vocab()

    raw_hotwords = raw_obj.get("hotwords", {})
    clean_hotwords: dict[str, float] = {}
    if isinstance(raw_hotwords, dict):
        for k, v in raw_hotwords.items():
            key_str = str(k).strip()
            if not key_str:
                continue
            try:
                num_val = float(v)
            except (TypeError, ValueError):
                continue
            if num_val != num_val:
                continue
            clean_hotwords[key_str] = round(max(-10.0, min(10.0, num_val)), 2)
    elif isinstance(raw_hotwords, list):
        for item in raw_hotwords:
            key_str = str(item).strip()
            if key_str:
                clean_hotwords[key_str] = 2.0

    raw_repl = raw_obj.get("replacements", {})
    clean_repl: dict[str, str] = {}
    if isinstance(raw_repl, dict):
        for k, v in raw_repl.items():
            key_str = str(k)
            if key_str:
                clean_repl[key_str] = str(v)

    return {"hotwords": clean_hotwords, "replacements": clean_repl}


def build_sequence_bias(processor_obj, hotwords_map: dict):
    """핫워드 사전을 Cohere ASR 토크나이저 기반 sequence_bias 목록으로 변환한다."""
    if processor_obj is None or not isinstance(hotwords_map, dict) or not hotwords_map:
        return None

    tok = getattr(processor_obj, "tokenizer", None)
    if tok is None:
        return None

    space_token_id = tok.convert_tokens_to_ids("\u2581")
    if not isinstance(space_token_id, int) or space_token_id < 0:
        space_ids = tok.encode(" ", add_special_tokens=False)
        space_token_id = int(space_ids[0]) if space_ids and len(set(space_ids)) == 1 else None
    bias_map: dict[tuple[int, ...], float] = {}

    def merge_bias(seq_tuple: tuple[int, ...], bias_val: float):
        prev_val = bias_map.get(seq_tuple)
        if prev_val is None or abs(bias_val) > abs(prev_val):
            bias_map[seq_tuple] = float(bias_val)

    for raw_word, raw_weight in hotwords_map.items():
        word = str(raw_word).strip()
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError):
            continue
        if not word or weight != weight or abs(weight) < 1e-6:
            continue

        raw_ids = [int(tid) for tid in tok.encode(word, add_special_tokens=False)]
        pure_ids = list(raw_ids)
        if space_token_id is not None:
            while pure_ids and pure_ids[0] == space_token_id:
                pure_ids.pop(0)
        if not pure_ids:
            continue

        if len(pure_ids) == 1:
            merge_bias((pure_ids[0],), round(weight, 4))
        else:
            if space_token_id is not None:
                merge_bias((space_token_id, pure_ids[0]), round(weight * 0.5, 4))
            for prefix_len in range(2, len(pure_ids) + 1):
                merge_bias(tuple(pure_ids[:prefix_len]), round(weight, 4))

    if not bias_map:
        return None
    return [[list(seq_tuple), float(val)] for seq_tuple, val in bias_map.items()]


def apply_replacements(text: str, replacements_map: dict) -> str:
    """긴 키 우선 단일 패스 정규식으로 단순 치환을 적용해 연쇄 치환을 방지한다."""
    if not text or not isinstance(replacements_map, dict):
        return text

    valid_items = [(str(k), str(v)) for k, v in replacements_map.items() if str(k)]
    if not valid_items:
        return text

    sorted_keys = sorted((k for k, _ in valid_items), key=len, reverse=True)
    mapping = {k: v for k, v in valid_items}
    pattern = re.compile("|".join(re.escape(k) for k in sorted_keys))
    return pattern.sub(lambda m: mapping[m.group(0)], text)


class PttVocabManager:
    """VoicePTT 전용 비공개 단어 사전 관리자. subtitle 프로파일에서는 절대 호출하지 않는다."""

    def __init__(self, logger):
        self.logger = logger
        self.vocab: dict = _default_vocab()
        self.sequence_bias: Optional[list] = None
        self.reload()

    def reload(self) -> dict:
        vocab_path = get_vocab_file_path()
        if not vocab_path.exists():
            self.vocab = _default_vocab()
            return self.vocab
        try:
            raw_obj = json.loads(vocab_path.read_text(encoding="utf-8"))
            self.vocab = _normalize_vocab(raw_obj)
        except Exception as exc:
            self.logger.error(f"PTT 비공개 단어 사전 로드 실패(기본 빈 사전 유지): {type(exc).__name__}")
            self.vocab = _default_vocab()
        return self.vocab

    def refresh_bias(self, processor_obj):
        hotwords_map = self.vocab.get("hotwords", {})
        self.sequence_bias = build_sequence_bias(processor_obj, hotwords_map)
        seq_count = len(self.sequence_bias) if self.sequence_bias else 0
        self.logger.info(
            f"PTT 핫워드 가중치 갱신: 단어 {len(hotwords_map)}개, 시퀀스 {seq_count}개"
        )

    def clear_bias(self):
        self.sequence_bias = None

    def apply_replacements(self, text: str) -> str:
        return apply_replacements(text, self.vocab.get("replacements", {}))

    def counts(self) -> tuple[int, int]:
        return len(self.vocab.get("hotwords", {})), len(self.vocab.get("replacements", {}))
