"""Small self-check of the ending rules: python test_ko_endings.py"""
from ko_endings import classify

CASES = {
    "네 맞습니다.": "final_formal",
    "예약을 변경하고 싶습니다": "final_formal",
    "감사합니다": "final_formal",
    "확인 좀 부탁드릴게요.": "final_q",
    "결제 가능할까요?": "final_q",
    "이거 맞죠": "final_q",
    "내일 되는 건가요": "final_q",
    "그렇게 해 주세요.": "final_q",
    "어제 주문했어요.": "final_stmt",
    "1775요": "final_stmt",
    "제가 어제 주문을 했는데요": "weak_polite",
    "영수증이 없거든요.": "weak_polite",
    "제 이름은 홍길동이고요": "cont_polite",
    "안녕하세요": "cont_polite",
    "번호 말씀드릴게요": "cont_polite",
    "제가요": "nonfinal",
    "어제 주문을 했는데": "nonfinal",
    "그래서 제가": "nonfinal",
    "음": "nonfinal",
    "010 1234": "nonfinal",
    "비가 오니까": "nonfinal",
    "가능합니까": "final_q",
    "": "empty",
}

if __name__ == "__main__":
    bad = [(t, classify(t), want) for t, want in CASES.items() if classify(t) != want]
    for t, got, want in bad:
        print(f"FAIL {t!r}: {got} (want {want})")
    print(f"{len(CASES) - len(bad)}/{len(CASES)} ok")
    raise SystemExit(1 if bad else 0)
