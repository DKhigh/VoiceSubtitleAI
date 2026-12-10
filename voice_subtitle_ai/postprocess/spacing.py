import re

_KOREAN_PARTICLES_PATTERN = (
    r"에서부터|으로부터|로부터|에서|에게|한테|으로|로|까지|부터|마저|조차|밖에|"
    r"처럼|보다|보단|하고|이랑|랑|이나|에는|에도|에만|이면|면|쯤|씩|째|들|뿐|대로|만큼|라도|이라도|마다|이든|든|든지|이든지|"
    r"에|은|는|이|가|을|를|의|과|와|도|만"
)
_KOREAN_ORIGINAL_RESTORE_SUFFIXES = _KOREAN_PARTICLES_PATTERN + r"|나|야|이야|이고|인데|거든|잖아"
_KOREAN_NUM_UNITS_PATTERN = (
    r"(?:년대|년도|년|월|일|시|분|초|시간|개월|주|살|세|명|개|번|회|차|층|호|원|달러|엔|유로|"
    r"퍼센트|프로|기가|메가|테라|배|점|위|등|화|편|권|장|잔|병|마리|대|곡|줄|칸|초반|중반|후반|짜리)"
    r"(?:짜리|에서부터|으로부터|로부터|에서|으로|로|까지|부터|이나|나|이랑|랑|에는|에도|에만|에|은|는|이|가|을|를|의|과|와|도|만)?"
)
_TRAILING_BOUNDARY = r"(?=$|[\s.,?!)\"'\]])"


def fix_token_boundary_spacing(text: str, original_text: str | None = None) -> str:
    """LLM 토크나이저가 영문·숫자·접미사 뒤에 불필요하게 넣은 공백과 회귀 띄어쓰기를 보정한다."""
    if not text:
        return text

    fixed = text
    if original_text:
        def _restore_original_attached(match_obj):
            token_part, suffix_part = match_obj.group(1), match_obj.group(2)
            joined = f"{token_part}{suffix_part}"
            if joined in original_text:
                return joined
            return match_obj.group(0)

        fixed = re.sub(
            r"([A-Za-z0-9/_+-]*[A-Za-z0-9])\s+([가-힣]+)",
            _restore_original_attached,
            fixed,
        )
        fixed = re.sub(
            rf"([A-Za-z0-9가-힣/_+-]+)\s+({_KOREAN_ORIGINAL_RESTORE_SUFFIXES}){_TRAILING_BOUNDARY}",
            _restore_original_attached,
            fixed,
        )

    fixed = re.sub(rf"(\d)\s+({_KOREAN_NUM_UNITS_PATTERN}){_TRAILING_BOUNDARY}", r"\1\2", fixed)
    fixed = re.sub(rf"(\d)\s+({_KOREAN_PARTICLES_PATTERN}){_TRAILING_BOUNDARY}", r"\1\2", fixed)
    fixed = re.sub(rf"([A-Za-z0-9/_+-]*[A-Za-z])\s+({_KOREAN_PARTICLES_PATTERN}){_TRAILING_BOUNDARY}", r"\1\2", fixed)
    return fixed
