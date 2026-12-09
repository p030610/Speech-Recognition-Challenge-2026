"""Korean utterance-completeness rules on an ASR transcript (no learned parts).

``classify(text)`` looks only at how the transcript ends and returns one of

    "final_q"      question / request endings: -까요, -나요, -죠, -주세요, -ㄹ게요, "-요?" ...
    "final_formal" formal endings: -습니다 / -ㅂ니다 / -십시오
    "final_stmt"   other polite sentence endings in -요 (했어요, 같아요, 1775요 ...)
    "weak_polite"  polite endings that often lead on to more speech: -는데요, -거든요
    "cont_polite"  polite but clearly "more is coming": -고요/-구요, greetings, "말씀드릴게요"
    "nonfinal"     anything else: connective endings, particles, fillers, bare nouns, digits
    "empty"        no transcript

The ending lists follow general Korean grammar (sentence-final vs connective endings).
A few general tweaks were made after looking at errors on Ext-dev (see README); no rule
names a specific sentence or speaker, and Ext-test was never looked at.
"""
from __future__ import annotations

import re

_KEEP = re.compile(r"[^0-9A-Za-z\uac00-\ud7a3]")
_TRAIL = " \t\r\n.,!~…。，！、\"'"

GREETINGS = ("안녕하세요", "안녕하십니까", "여보세요", "수고하십니다", "수고많으십니다")
# "I will now tell you ..." : the content follows after a short pause
ANNOUNCE = ("말씀드릴게요", "말씀드리겠습니다", "불러드릴게요", "불러드리겠습니다", "알려드릴게요",
            "알려드리겠습니다", "말할게요", "얘기할게요", "이야기할게요", "설명드릴게요", "설명드리겠습니다")
# -고요 that is a real sentence end (quotation / intention), not the connective -고 + 요
GOYO_FINAL = ("려고요", "려구요", "다고요", "다구요", "라고요", "라구요", "냐고요", "냐구요", "자고요", "자구요")
Q_YO = ("까요", "나요", "죠", "지요", "래요", "어때요", "어떡해요")
# topic word + 요 ("제가요, ...") : the speaker is only starting a sentence
TOPIC_YO = ("제가요", "저는요", "저도요", "그게요", "이게요", "그건요", "이건요", "혹시요", "일단요",
            "근데요", "그런데요", "그래서요", "그러니까요", "그니까요", "그러면요", "그리고요")
_GREET_RE = re.compile(r"(안녕.{0,3}세요|안녕.{0,3}니까|여보세요)$")
REQ_YO = ("주세요", "게요", "바라요", "부탁해요", "부탁드려요", "주시겠어요", "주실래요", "싶어요", "하세요")


def _jong(ch: str) -> int:
    """Final-consonant index of a Hangul syllable (0 = none, 17 = ㅂ)."""
    o = ord(ch) - 0xAC00
    return o % 28 if 0 <= o < 11172 else -1


def normalize(text: str) -> tuple[str, bool]:
    """Return (letters and digits only, ends-with-question-mark)."""
    raw = (text or "").strip().rstrip(_TRAIL)
    is_q = raw.endswith(("?", "？"))
    return _KEEP.sub("", raw), is_q


def classify(text: str) -> str:
    s, is_q = normalize(text)
    if not s:
        return "empty"
    if s.endswith(GREETINGS) or s.endswith(ANNOUNCE) or _GREET_RE.search(s):
        return "cont_polite"
    if s.endswith("감사"):                      # "감사(합니다)" with the last syllables lost by the ASR
        return "final_formal"
    if s.endswith("요"):
        if s.endswith(TOPIC_YO):
            return "nonfinal"
        if s.endswith(("고요", "구요")) and not s.endswith(GOYO_FINAL):
            return "cont_polite"
        if s.endswith(("데요", "거든요")):
            return "weak_polite"
        if s.endswith(Q_YO) or s.endswith(REQ_YO):
            return "final_q"
        if s.endswith("가요") and len(s) >= 3 and _jong(s[-3]) == 4:   # -ㄴ가요 (인가요, 건가요, 한가요)
            return "final_q"
        if is_q:
            return "final_q"
        return "final_stmt"
    if s.endswith("죠"):
        return "final_q"
    if s.endswith(("니다", "십시오", "십시요")):
        return "final_formal"
    if s.endswith("니까") and len(s) >= 3 and _jong(s[-3]) == 17:      # -습니까 / -ㅂ니까
        return "final_q"
    # A bare "?" after a non-final ending is not trusted: the ASR also prints it on cut-off phrases.
    return "nonfinal"


CLASSES = ("empty", "nonfinal", "cont_polite", "weak_polite", "final_stmt", "final_formal", "final_q")
