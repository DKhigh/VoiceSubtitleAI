"""
무-LLM 스마트 후처리 엔진 (VoiceSubtitleAI 방향성 A)
1. 파일명/제목 시드 + 문서 내 한글 자모 음운 유사도 기반 고유명사 자동 일관화
2. 규칙 기반 한국어 수사·단위 정규화
3. 무-LLM 2단계 자동 제목/파일명 생성기
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


CHOSUNG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
JUNGSUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
JONGSUNG = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ",
    "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ",
    "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]

VOWEL_EQUIV = {"ㅐ": "ㅔ", "ㅒ": "ㅖ", "ㅙ": "ㅚ", "ㅞ": "ㅚ", "ㅢ": "ㅣ"}
CODA_EQUIV = {
    "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄳ": "ㄱ",
    "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
    "ㅍ": "ㅂ", "ㅄ": "ㅂ",
}

PARTICLES = (
    "이거든요", "입니다", "이에요", "이네요", "예요", "이죠",
    "이라고", "라는", "한테", "에서", "에게", "부터", "까지", "처럼", "보다",
    "이랑", "랑", "하고", "께서", "께서도",
    "님께서", "님이", "님은", "님을", "님의", "님도", "님과", "님께", "님",
    "씨가", "씨는", "씨를", "씨의", "씨도", "씨",
    "은", "는", "이", "가", "을", "를", "의", "도", "만", "과", "와", "로", "으로", "에", "야", "아",
)
PARTICLES_SORTED = tuple(sorted(PARTICLES, key=len, reverse=True))

PREDICATE_ENDING_RE = re.compile(
    r"(합니다|됩니다|입니다|습니다|ㅂ니다|하죠|되죠|이죠|해요|돼요|에요|예요|세요|"
    r"아요|어요|나요|가요|까요|네요|군요|거든요|잖아요|더라고요|냐면요|냐면|"
    r"다고요|다고|라고요|라고|하다|했다|하는|하고|하면|해서|하게|했던|"
    r"되다|됐다|되는|되고|되면|돼서|되게|됐던|는데|지만|니까|려고|면서|다가|"
    r"는데도|더라도|스럽|적인|적으로)$"
)

KOREAN_SURNAMES = set(
    "김이박최정강조윤장임한오서신권황안송전홍유고문양손배조백허남심노하곽성차주우구"
    "신임나전민유진지엄채원천방공강현함변염여추도소석선설마길연위표명기반왕금옥육인맹제모탁국어은편용"
)

COMMON_STOPWORDS = {
    "사회초년생", "이야기", "사람", "사람들", "선생님", "아나운서", "목소리",
    "말하기", "질문", "대답", "생각", "느낌", "기분", "표정", "분위기",
    "상황", "경우", "부분", "정도", "시간", "순간", "오늘", "지금", "이제", "여기", "거기",
    "우리", "저희", "여러분", "본인", "상대방", "어머니", "아버지", "선배님", "후배님",
    "회사원", "직장인", "면접관", "발표자", "청중들", "유튜브", "방송국", "인터뷰", "프로그램",
    "그래서", "그런데", "하지만", "그리고", "그러면", "그렇지", "그렇죠", "맞아요", "아니에요",
    "강의", "강연", "방송", "영상", "채널", "댓글", "구독", "좋아요", "아니요", "전문가",
    "커뮤니케이션", "프레젠테이션", "커뮤니티", "프리젠테이션", "이해관계",
    "화술", "특강", "대화", "스피치", "진짜", "정말", "약간", "조금", "사실", "원래", "솔직히",
    "그냥", "계속", "항상", "보통", "대부분", "갑자기", "어쨌든", "왜냐하면", "무엇", "어떻게",
}

NATIVE_HOURS = {
    "열두": "12", "열한": "11", "열": "10", "아홉": "9", "여덟": "8",
    "일곱": "7", "여섯": "6", "다섯": "5", "네": "4", "세": "3", "두": "2", "한": "1",
}
SINO_NUMS = {
    "구십": "90", "팔십": "80", "칠십": "70", "육십": "60", "오십": "50",
    "사십": "40", "삼십": "30", "이십": "20", "십": "10",
    "구": "9", "팔": "8", "칠": "7", "육": "6", "오": "5",
    "사": "4", "삼": "3", "이": "2", "일": "1",
}

_HOUR_RE = re.compile(
    r"(?<![가-힣])(" + "|".join(NATIVE_HOURS.keys()) + r")[ \t]+시(?=[ \t,.?!]|에|부터|까지|반|$)"
)
_SINO_UNIT_RE = re.compile(
    r"(?<![가-힣])(구십|팔십|칠십|육십|오십|사십|삼십|이십|십|구|팔|칠|육|오|사|삼|이|일)"
    r"[ \t]+(번|단계|대|분|초|층|호)(?=[ \t,.?!]|에|은|는|이|가|을|를|으로|로|부터|까지|째|씩|$)"
)

_GENERIC_FILENAME_RE = re.compile(
    r"^(?:recording|record|audio|video|voice|clip|track|memo|file|vid|aud|img|rec|"
    r"녹음|음성|영상|동영상|파일|제목\s*없음|새\s*녹음|카카오톡|카톡|통화)"
    r"[\s_\-0-9()]*$",
    re.IGNORECASE,
)
_TIMESTAMP_ONLY_RE = re.compile(r"^[\d\s_\-.:()]+$")
_WIN_FORBIDDEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def to_phonetic_jamo(text: str) -> str:
    """한글 문자열을 ASR 발음 혼동이 정규화된 자모 시퀀스로 변환."""
    out: list[str] = []
    for pos, ch in enumerate(text):
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            idx = code - 0xAC00
            c = CHOSUNG[idx // 588]
            v = JUNGSUNG[(idx % 588) // 28]
            t = JONGSUNG[idx % 28]
            if pos > 0 and c == "ㅎ":
                c = "ㅇ"
            v = VOWEL_EQUIV.get(v, v)
            t = CODA_EQUIV.get(t, t)
            out.append(c + v + t)
        else:
            out.append(ch)
    return "".join(out)


def jamo_edit_distance(ja: str, jb: str, max_diff: int = 3) -> int:
    if ja == jb:
        return 0
    la, lb = len(ja), len(jb)
    if abs(la - lb) > max_diff:
        return 99
    prev = list(range(lb + 1))
    for i, ca in enumerate(ja, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(jb, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def strip_particle(token: str) -> tuple[str, str]:
    for p in PARTICLES_SORTED:
        if token.endswith(p) and len(token) - len(p) >= 2:
            return token[: -len(p)], p
    return token, ""


def _strip_line_timestamps(text: str) -> str:
    return "\n".join(re.sub(r"^\[[\d:. -]+\]\s*", "", ln) for ln in text.splitlines())


def clean_filename_stem(source_filename: str) -> str:
    """원본 파일명에서 타임스탬프·시퀀스 번호·_raw 접미사 등 잡음 제거."""
    if not source_filename:
        return ""
    stem = Path(source_filename).stem
    stem = re.sub(r"^\d{10,}_\d+_", "", stem)
    stem = re.sub(r"^\d{8}[_-]\d{6}[_-]?", "", stem)
    stem = re.sub(r"(_raw|_cleaned|_final|_sub|_subtitle|_ko|_en|_vllm)+$", "", stem, flags=re.IGNORECASE)
    stem = _WIN_FORBIDDEN_RE.sub(" ", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" _-.")
    return stem


def probe_media_title(media_path: str | Path | None) -> str:
    """ffprobe로 영상/오디오 컨테이너의 title 메타데이터를 추출 (실패 시 빈 문자열)."""
    if not media_path:
        return ""
    p = Path(media_path)
    if not p.exists():
        return ""
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(p)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            title = (data.get("format", {}).get("tags", {}) or {}).get("title", "")
            title = _WIN_FORBIDDEN_RE.sub(" ", str(title))
            title = re.sub(r"\s+", " ", title).strip(" _-.")
            if len(title) >= 2 and not _GENERIC_FILENAME_RE.match(title) and not _TIMESTAMP_ONLY_RE.match(title):
                return title
    except Exception:
        pass
    return ""


_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_REPEAT_PAIR_RE = re.compile(r"(.{2})\1{1,}")


def _is_repetitive_noise_token(token: str) -> bool:
    """'오오오오오오', '하하하하', '네네네네' 같은 반복 감탄사·환각 토큰을 판별한다."""
    t = (token or "").strip()
    if not t:
        return True
    if len(t) >= 2 and len(set(t)) == 1:
        return True
    if _REPEAT_CHAR_RE.search(t):
        return True
    if len(t) >= 4 and len(set(t)) <= 2:
        return True
    if len(t) >= 4 and _REPEAT_PAIR_RE.fullmatch(t):
        return True
    return False


def unify_proper_nouns(
    text: str,
    source_title: str = "",
) -> tuple[str, dict[str, Any]]:
    """
    1단계 후처리: 제목 시드 + 문서 내 한글 자모 음운 유사도 기반 고유명사 자동 일관화.
    """
    if not text or not text.strip():
        return text, {"anchors": [], "replacements": {}, "total_replaced": 0}

    body_text = _strip_line_timestamps(text)

    # 1) 제목/파일명에서 시드 후보 추출
    clean_title = clean_filename_stem(source_title)
    title_seeds: list[str] = []
    for tok in re.findall(r"[가-힣]{2,10}", clean_title):
        stem, _ = strip_particle(tok)
        if len(stem) >= 3 and stem not in COMMON_STOPWORDS and not PREDICATE_ENDING_RE.search(stem) and not _is_repetitive_noise_token(stem):
            title_seeds.append(stem)

    # 2) 본문 명사 어간 빈도 집계
    stem_counts: Counter[str] = Counter()
    for tok in re.findall(r"[가-힣]+", body_text):
        if len(tok) < 3 or len(tok) > 10:
            continue
        stem, _ = strip_particle(tok)
        if len(stem) >= 3 and stem not in COMMON_STOPWORDS and not PREDICATE_ENDING_RE.search(stem):
            stem_counts[stem] += 1

    # 3) 경어/직함 결합 3음절 인명 집계
    honorific_counts: Counter[str] = Counter(
        m.group(1)
        for m in re.finditer(
            r"(?<![가-힣])([가-힣]{3})[ \t]*(?:님|씨|선배|아나운서|작가|교수|대표|감독|피디|PD|형님|누나|형)(?:님|씨)?(?:께서|에게|한테|에서|이랑|하고|이|가|은|는|을|를|의|과|와|도|께|랑)?(?![가-힣])",
            body_text,
        )
        if m.group(1) not in COMMON_STOPWORDS and not PREDICATE_ENDING_RE.search(m.group(1))
    )

    # 4) 고신뢰 기준 앵커 선정
    anchors: set[str] = set()
    for s in title_seeds:
        if stem_counts[s] >= 2:
            anchors.add(s)
    # [PRECISION_GUARD_V2] 3음절 인명 앵커는 한국어 성씨로 시작해야 하며 구어체 호칭(-이) 제외
    for name, cnt in honorific_counts.items():
        if cnt >= 2 and name[0] in KOREAN_SURNAMES and not name.endswith('이'):
            anchors.add(name)
    for s, cnt in stem_counts.items():
        if len(s) >= 5 and cnt >= 5:
            anchors.add(s)
        elif len(s) == 3 and s[0] in KOREAN_SURNAMES and s[2] in "희혜호현" and cnt >= 3:
            anchors.add(s)

    # 앵커 간 음운 중복 정리 (제목 시드 우선 > 경어 빈도 > 전체 빈도, ㅎ/희 정표기 우선)
    anchor_list = sorted(anchors, key=lambda a: (a not in title_seeds, -honorific_counts[a], -stem_counts[a]))
    final_anchors: list[str] = []
    for a in anchor_list:
        ja = to_phonetic_jamo(a)
        dup = False
        for kept in list(final_anchors):
            jk = to_phonetic_jamo(kept)
            if len(a) == len(kept) and ja[0] == jk[0] and jamo_edit_distance(ja, jk) <= 2:
                if len(a) == 3 and a[2] in "희혜" and kept[2] == "이" and kept not in title_seeds:
                    final_anchors.remove(kept)
                    final_anchors.append(a)
                dup = True
                break
        if not dup:
            final_anchors.append(a)

    if not final_anchors:
        return text, {"anchors": [], "replacements": {}, "total_replaced": 0}

    # 5) 단일 어절 음운 변형 매핑 탐색
    single_map: dict[str, str] = {}
    for anchor in sorted(final_anchors, key=len, reverse=True):
        ja = to_phonetic_jamo(anchor)
        for cand, _cnt in stem_counts.items():
            if cand == anchor or cand in final_anchors or cand in COMMON_STOPWORDS:
                continue
            if cand.startswith(anchor):
                continue
            if len(anchor) == 3 and len(cand) != 3:
                continue
            if len(anchor) >= 4 and abs(len(cand) - len(anchor)) > 1:
                continue
            # '-히'로 끝나는 한국어 부사(당연히, 확실히, 자연히 등)는 절대 치환하지 않음
            if cand.endswith('히'):
                continue
            jb = to_phonetic_jamo(cand)
            if len(anchor) == 3 and cand[0] != anchor[0]:
                continue
            # 제목 시드가 아닌 앵커가 자신보다 빈도가 높은 정상 표기를 역치환하지 않도록 차단 (희/혜 정표기 예외)
            _is_canonical_hee = (len(anchor) == 3 and anchor[2] in '희혜' and cand[2] == '이')
            if anchor not in title_seeds and not _is_canonical_hee and stem_counts[anchor] < _cnt:
                continue
            dist = jamo_edit_distance(ja, jb)
            sim = 1.0 - dist / max(len(ja), len(jb))
            if (len(anchor) == 3 and dist <= 2 and sim >= 0.75) or (len(anchor) >= 4 and dist <= 3 and sim >= 0.78):
                single_map[cand] = anchor

    # 6) 띄어쓰기로 분리된 5음절 이상 고유명사 변형 탐색 (예: "지시 인사이드" -> "지식인사이드")
    split_map: dict[str, str] = {}
    for anchor in [a for a in final_anchors if len(a) >= 5]:
        ja = to_phonetic_jamo(anchor)
        for m in re.finditer(r"(?<![가-힣])([가-힣]{2,4})[ \t]+([가-힣]{2,7})(?![가-힣])", body_text):
            w1 = m.group(1)
            w2_stem, _ = strip_particle(m.group(2))
            joined = w1 + w2_stem
            if joined == anchor or abs(len(joined) - len(anchor)) > 1:
                continue
            jb = to_phonetic_jamo(joined)
            if ja[0] != jb[0]:
                continue
            dist = jamo_edit_distance(ja, jb)
            sim = 1.0 - dist / max(len(ja), len(jb))
            if dist <= 3 and sim >= 0.78:
                split_map[f"{w1} {w2_stem}"] = anchor

    # 7) 원문 치환 (타임스탬프 보존, 조사 보존)
    applied_counts: Counter[str] = Counter()
    result = text

    for phrase, anchor in sorted(split_map.items(), key=lambda kv: -len(kv[0])):
        parts = phrase.split(" ", 1)
        pat = re.compile(rf"(?<![가-힣]){re.escape(parts[0])}[ \t]+{re.escape(parts[1])}")
        result, n = pat.subn(anchor, result)
        if n > 0:
            applied_counts[f"{phrase} -> {anchor}"] += n

    for cand, anchor in sorted(single_map.items(), key=lambda kv: -len(kv[0])):
        pat = re.compile(
            rf"(?<![가-힣]){re.escape(cand)}(?=$|[^가-힣]|(?:{'|'.join(PARTICLES_SORTED)})(?=$|[^가-힣]))"
        )
        result, n = pat.subn(anchor, result)
        if n > 0:
            applied_counts[f"{cand} -> {anchor}"] += n

    return result, {
        "anchors": final_anchors,
        "replacements": dict(applied_counts),
        "total_replaced": sum(applied_counts.values()),
    }


def normalize_korean_numbers(text: str) -> tuple[str, int]:
    """
    2단계 후처리: 규칙 기반 한국어 수사·단위 정규화.
    예: '아홉 시' -> '9시', '삼십 대' -> '30대', '일 번' -> '1번', '삼 단계' -> '3단계'
    가드레일: '이 분'(this person) 등 오치환 소지가 있는 표현은 건너뜀.
    """
    if not text:
        return text, 0

    total = 0

    def _rep_hour(m: re.Match[str]) -> str:
        nonlocal total
        total += 1
        return f"{NATIVE_HOURS[m.group(1)]}시"

    def _rep_sino(m: re.Match[str]) -> str:
        nonlocal total
        num_word, unit = m.group(1), m.group(2)
        # '이 분'은 'this person(이분)'과 혼동 가능하므로 보수적으로 제외
        if num_word == "이" and unit == "분":
            return m.group(0)
        total += 1
        return f"{SINO_NUMS[num_word]}{unit}"

    out = _HOUR_RE.sub(_rep_hour, text)
    out = _SINO_UNIT_RE.sub(_rep_sino, out)
    return out, total


def suggest_output_title(
    source_filename: str,
    text: str,
    media_title: str = "",
    max_len: int = 55,
) -> str:
    """
    3단계 후처리: 무-LLM 2단계 자동 제목/파일명 생성기.
    - 1순위: 미디어 메타데이터(title) 또는 의미 있는 원본 파일명에서 잡음(타임스탬프/_raw 등) 정제
    - 2순위: 녹음_001.m4a 등 무의미한 파일명일 때 도입부+전체 본문 핵심 명사 3~4개 조합
    """
    # 1순위-A: 컨테이너 메타데이터 제목
    if media_title:
        cleaned_meta = clean_filename_stem(media_title)
        if len(cleaned_meta) >= 2 and not _GENERIC_FILENAME_RE.match(cleaned_meta) and not _TIMESTAMP_ONLY_RE.match(cleaned_meta):
            return cleaned_meta[:max_len].strip(" _-.")

    # 1순위-B: 원본 파일명 정제
    cleaned_src = clean_filename_stem(source_filename)
    if len(cleaned_src) >= 2 and not _GENERIC_FILENAME_RE.match(cleaned_src) and not _TIMESTAMP_ONLY_RE.match(cleaned_src):
        return cleaned_src[:max_len].strip(" _-.")

    # 2순위: 본문 핵심 고유명사 + 도입부/고빈도 명사 키워드 자동 추출
    body = _strip_line_timestamps(text or "")
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    intro_text = "\n".join(lines[: max(20, len(lines) // 10)])

    title_stopwords = COMMON_STOPWORDS | {
        "근데", "이렇게", "그렇게", "저렇게", "거죠", "거야", "거예요", "거에요", "거든",
        "이런", "그런", "저런", "이게", "그게", "저게", "이거", "그거", "저거", "이것", "그것", "저것",
        "제가", "저는", "저도", "저를", "저의", "내가", "나는", "나도", "나를", "네가", "너는", "우리", "너희", "자기", "누구", "누가", "무슨", "어떤", "어느", "어디",
        "많이", "너무", "되게", "엄청", "아마", "일단", "다시", "바로", "같이", "혼자", "먼저", "결국",
        "거의", "그때", "이때", "하나", "하나도", "모든", "모두", "다른", "같은", "있는", "없는",
        "있어요", "없어요", "있죠", "없죠", "있고", "없고", "있으면", "없으면", "하는", "되는",
        "뭔가", "뭐가", "뭐지", "뭐냐면", "아니", "아닌", "아니라", "말고", "말이", "말을", "말씀",
        "있는데", "없는데", "할", "때문", "때문에", "위해", "대한", "통해", "대해", "관련",
        "일단", "원래", "그래", "그걸", "이걸", "저걸", "그건", "이건", "저건", "거기서", "여기서",
        "오케", "오케이", "아하", "우와", "와우", "아이", "아이고", "에이", "어머", "대박",
        "잠깐", "잠시", "지금", "오늘", "내일", "어제", "그냥", "진짜", "완전", "약간", "조금",
        "사실", "솔직히", "어쨌든", "그러니까", "그래서", "그런데", "하지만", "그리고", "또는",
        "맞아", "맞아요", "그래요", "아니요", "안녕", "감사", "고마", "괜찮", "아무", "누군가",
    }

    scores: Counter[str] = Counter()
    # 문서 내 자동 탐지된 고유명사 앵커에 높은 가중치 부여
    _, pn_info = unify_proper_nouns(body, source_title="")
    for idx_a, anchor in enumerate(pn_info.get("anchors", [])[:3]):
        if not _is_repetitive_noise_token(anchor) and anchor not in title_stopwords:
            scores[anchor] += 500 - idx_a * 50

    for chunk, weight in ((intro_text, 2), (body, 1)):
        for tok in re.findall(r"[가-힣]+|[A-Za-z][A-Za-z0-9]{2,12}", chunk):
            if re.match(r"^[가-힣]+$", tok):
                stem, _ = strip_particle(tok)
                if len(stem) < 2 or len(stem) > 8 or stem in title_stopwords or _is_repetitive_noise_token(stem) or PREDICATE_ENDING_RE.search(stem):
                    continue
                if re.search(r"(있|없|같|많|적|좋|싫|크|작|보|주|받|알|모르|싶|갔|왔)$", stem):
                    continue
                scores[stem] += weight
            else:
                if tok.lower() in {"the", "and", "for", "you", "this", "that", "with", "okay", "yeah"} or _is_repetitive_noise_token(tok):
                    continue
                scores[tok] += weight

    top_keywords = [w for w, _ in scores.most_common(4)]
    if top_keywords:
        date_prefix = datetime.now().strftime("%Y%m%d")
        candidate = f"{date_prefix}_{'_'.join(top_keywords)}"
        candidate = _WIN_FORBIDDEN_RE.sub("", candidate).strip(" _-.")
        return candidate[:max_len]

    return cleaned_src or f"transcript_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def apply_smart_postprocess(
    text: str,
    source_filename: str = "",
    media_title: str = "",
    enable_proper_nouns: bool = True,
    enable_numbers: bool = True,
) -> tuple[str, dict[str, Any]]:
    """스마트 후처리 통합 진입점."""
    out = text
    pn_stats: dict[str, Any] = {"anchors": [], "replacements": {}, "total_replaced": 0}
    num_replaced = 0

    if enable_proper_nouns:
        out, pn_stats = unify_proper_nouns(out, source_title=media_title or source_filename)
    if enable_numbers:
        out, num_replaced = normalize_korean_numbers(out)

    suggested_title = suggest_output_title(source_filename, out, media_title=media_title)
    return out, {
        "proper_noun_anchors": pn_stats["anchors"],
        "proper_noun_replacements": pn_stats["replacements"],
        "proper_noun_count": pn_stats["total_replaced"],
        "number_normalized_count": num_replaced,
        "suggested_title": suggested_title,
    }


def apply_smart_postprocess_segments(
    segments: list[tuple[float, float, str]],
    source_filename: str = "",
    media_title: str = "",
    enable_proper_nouns: bool = True,
    enable_numbers: bool = True,
) -> tuple[list[tuple[float, float, str]], int, dict[str, Any]]:
    """세그먼트 리스트[(start, end, text)] 단위로 문서 전체 일관 후처리를 적용."""
    if not segments:
        return list(segments), 0, {"proper_noun_count": 0, "number_normalized_count": 0}

    sep = "\n<<<SEG_BOUNDARY>>>\n"
    joined = sep.join(seg_text for _, _, seg_text in segments)
    processed, stats = apply_smart_postprocess(
        joined,
        source_filename=source_filename,
        media_title=media_title,
        enable_proper_nouns=enable_proper_nouns,
        enable_numbers=enable_numbers,
    )
    parts = processed.split(sep)
    if len(parts) != len(segments):
        return list(segments), 0, stats

    updated: list[tuple[float, float, str]] = []
    changed = 0
    for (s_time, e_time, orig_text), new_text in zip(segments, parts):
        if new_text != orig_text:
            changed += 1
        updated.append((s_time, e_time, new_text))
    return updated, changed, stats
