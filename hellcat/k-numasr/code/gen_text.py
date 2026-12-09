"""Hellcat / K-NumASR: training sentences with numbers, written form (target) + spoken form (TTS input).

Own sentence frames (not the benchmark's), broader number types, the benchmark's number-reading rules
(knumasr/korean_numbers.py) for the spoken form.  Any sentence identical to a benchmark sentence is dropped.

  python gen_text.py --n 4200 --seed 7 --out data/syn_text.csv
"""
import argparse, csv, os, random, re, sys

KN = os.environ.get("KNUM_REPO", r"K-NumASR")
sys.path.insert(0, KN)
from knumasr.korean_numbers import digit_read, month_read, native_read, sino_read  # noqa: E402

NAMES = ["지수", "민준", "서윤", "예준", "하린", "시우", "유나", "건우", "채원", "도현", "소율", "태윤", "가은", "준서", "나연", "우진",
         "김 과장", "박 대리", "이 선생", "최 팀장", "정 교수", "강 기사"]
BANKS = ["국민은행", "신한은행", "우리은행", "하나은행", "농협은행", "기업은행", "카카오뱅크", "토스뱅크", "새마을금고", "우체국", "수협", "부산은행", "대구은행", "케이뱅크", "SC제일은행"]
ITEMS = [("사과", "개"), ("귤", "개"), ("계란", "개"), ("커피", "잔"), ("맥주", "병"), ("물", "병"), ("책", "권"), ("공책", "권"), ("고양이", "마리"),
         ("강아지", "마리"), ("생선", "마리"), ("양말", "켤레"), ("신발", "켤레"), ("자동차", "대"), ("컴퓨터", "대"), ("종이", "장"), ("표", "장"),
         ("밥", "그릇"), ("라면", "봉지"), ("꽃", "송이"), ("연필", "자루"), ("의자", "개"), ("상자", "개")]
PLACES = ["서울", "부산", "대전", "광주", "인천", "제주", "수원", "대구", "울산", "춘천"]


def has_batchim(ch):
    if not ("가" <= ch <= "힣"):
        return False
    return (ord(ch) - 0xAC00) % 28 != 0


def rieul(ch):
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 == 8


def last_hangul(s):
    m = re.findall(r"[가-힣]", s)
    return m[-1] if m else "가"


def josa(spoken, kind):
    c = last_hangul(spoken)
    b = has_batchim(c)
    return {"이가": "이" if b else "가", "을를": "을" if b else "를", "은는": "은" if b else "는", "과와": "과" if b else "와",
            "으로": "로" if (not b or rieul(c)) else "으로", "이에요": "이에요" if b else "예요", "이다": "입니다"}[kind]


def rd(rng, k):
    return "".join(str(rng.randint(0, 9)) for _ in range(k))


def dread(g, rng, zero):
    s = digit_read(g)
    return s.replace("공", "영") if zero == "영" else s


def fill(rng, frames, w, s, **kw):
    """frames: list of (written, spoken) with {w} {s} and josa slots {j:<kind>} that agree with the spoken number."""
    fw, fs = rng.choice(frames)
    for kind in ["이가", "을를", "은는", "과와", "으로", "이에요"]:
        tag = "{j:%s}" % kind
        if tag in fw:
            j = josa(s, kind)
            fw, fs = fw.replace(tag, j), fs.replace(tag, j)
    return fw.format(w=w, **kw), fs.format(s=s, **kw)


def phone(rng):
    k = rng.choice(["mobile"] * 5 + ["seoul", "region", "region", "rep", "070"])
    if k == "mobile":
        g = ["010", rd(rng, 4), rd(rng, 4)]
    elif k == "seoul":
        g = ["02", rd(rng, rng.choice([3, 4])), rd(rng, 4)]
    elif k == "region":
        g = [rng.choice(["031", "032", "033", "041", "042", "043", "051", "052", "053", "054", "055", "061", "062", "063", "064"]), rd(rng, rng.choice([3, 4])), rd(rng, 4)]
    elif k == "rep":
        g = [rng.choice(["1588", "1577", "1544", "1661", "1600", "1644", "1599", "1800", "1899"]), rd(rng, 4)]
    else:
        g = ["070", rd(rng, 4), rd(rng, 4)]
    zero = "영" if rng.random() < 0.2 else "공"
    w = "-".join(g)
    s = (rng.choice([" ", ", "])).join(dread(x, rng, zero) for x in g)
    frames = [("제 휴대폰 번호는 {w}{j:이에요}.", "제 휴대폰 번호는 {s}{j:이에요}."), ("{w}번{j:으로} 전화 부탁드립니다.", "{s}번{j:으로} 전화 부탁드립니다."),
              ("{n} 님 연락처는 {w}입니다.", "{n} 님 연락처는 {s}입니다."), ("혹시 {w} 맞으세요?", "혹시 {s} 맞으세요?"),
              ("예약 변경은 {w}{j:으로} 문의하세요.", "예약 변경은 {s}{j:으로} 문의하세요."), ("사무실 대표 번호는 {w}입니다.", "사무실 대표 번호는 {s}입니다."),
              ("급한 일이면 {w}{j:으로} 문자 주세요.", "급한 일이면 {s}{j:으로} 문자 주세요."), ("방금 {w}에서 부재중 전화가 왔어요.", "방금 {s}에서 부재중 전화가 왔어요."),
              ("배달 기사님 번호가 {w}{j:이에요}.", "배달 기사님 번호가 {s}{j:이에요}."), ("{w}, 이 번호로 다시 걸어 주시겠어요?", "{s}, 이 번호로 다시 걸어 주시겠어요?"),
              ("병원 접수처는 {w}번입니다.", "병원 접수처는 {s}번입니다."), ("새 번호는 {w}{j:으로} 바뀌었어요.", "새 번호는 {s}{j:으로} 바뀌었어요.")]
    return fill(rng, frames, w, s, n=rng.choice(NAMES))


def account(rng):
    lay = rng.choice([[3, 2, 6], [4, 3, 6], [3, 6, 2, 3], [6, 2, 6], [3, 4, 4, 2], [3, 3, 6], [4, 2, 7], [3, 6, 5], [3, 2, 5, 1], [4, 4, 4]])
    g = [rd(rng, k) for k in lay]
    zero = "영" if rng.random() < 0.25 else "공"
    w = "-".join(g)
    s = (rng.choice([" ", ", ", " 다시 "] if rng.random() < 0.15 else [" ", ", "])).join(dread(x, rng, zero) for x in g)
    b = rng.choice(BANKS)
    frames = [("{b} {w}{j:으로} 보내 주시면 됩니다.", "{b} {s}{j:으로} 보내 주시면 됩니다."), ("입금 계좌는 {b} {w}입니다.", "입금 계좌는 {b} {s}입니다."),
              ("제 계좌번호는 {w}{j:이에요}.", "제 계좌번호는 {s}{j:이에요}."), ("예금주 {n}, {b} {w} 맞습니까?", "예금주 {n}, {b} {s} 맞습니까?"),
              ("회비는 {w} 계좌로 내 주세요.", "회비는 {s} 계좌로 내 주세요."), ("{b} 계좌 {w}{j:으로} 송금 완료했습니다.", "{b} 계좌 {s}{j:으로} 송금 완료했습니다."),
              ("가상계좌 {w}에 기한 내 입금 바랍니다.", "가상계좌 {s}에 기한 내 입금 바랍니다."), ("통장 번호가 {w} 맞나 확인해 주세요.", "통장 번호가 {s} 맞나 확인해 주세요.")]
    return fill(rng, frames, w, s, b=b, n=rng.choice(NAMES))


def amount(rng):
    sc = rng.choice(["s", "s", "m", "m", "m", "l", "l", "h", "odd"])
    v = {"s": rng.randint(1, 99) * 100, "m": rng.randint(1, 999) * 1000, "l": rng.randint(100, 99999) * 1000, "h": rng.randint(1, 999) * 10 ** 7,
         "odd": rng.randint(1000, 9999999)}[sc]
    w, s = f"{v:,}원", sino_read(v) + " 원"
    frames = [("오늘 쓴 돈은 모두 {w}입니다.", "오늘 쓴 돈은 모두 {s}입니다."), ("{w}{j:을를} 이체했습니다.", "{s}{j:을를} 이체했습니다."),
              ("이번 달 전기 요금이 {w} 나왔어요.", "이번 달 전기 요금이 {s} 나왔어요."), ("영수증에 {w}{j:이라고} 적혀 있어요.", "영수증에 {s}{j:이라고} 적혀 있어요."),
              ("보증금은 {w}입니다.", "보증금은 {s}입니다."), ("{n} 씨가 {w}{j:을를} 빌려 갔어요.", "{n} 씨가 {s}{j:을를} 빌려 갔어요."),
              ("할인해서 {w}에 샀어요.", "할인해서 {s}에 샀어요."), ("통장 잔액이 {w}밖에 없어요.", "통장 잔액이 {s}밖에 없어요."),
              ("연봉이 {w}{j:으로} 올랐대요.", "연봉이 {s}{j:으로} 올랐대요."), ("택시비로 {w} 냈어요.", "택시비로 {s} 냈어요."),
              ("이 가방은 {w}{j:이에요}.", "이 가방은 {s}{j:이에요}.")]
    fw, fs = fill(rng, [(a.replace("{j:이라고}", "이라고"), b.replace("{j:이라고}", "이라고")) for a, b in frames], w, s, n=rng.choice(NAMES))
    return fw, fs


def datetime(rng):
    r = rng.random()
    if r < 0.4:
        y, m, d = rng.randint(1950, 2035), rng.randint(1, 12), rng.randint(1, 31 if rng.random() < 0.5 else 28)
        w, s = f"{y}년 {m}월 {d}일", f"{sino_read(y)} 년 {month_read(m)} {sino_read(d)} 일"
        frames = [("우리는 {w}에 결혼했어요.", "우리는 {s}에 결혼했어요."), ("마감일은 {w}까지입니다.", "마감일은 {s}까지입니다."),
                  ("{w}{j:은는} 제 생일이에요.", "{s}{j:은는} 제 생일이에요."), ("출국 날짜는 {w}{j:으로} 잡았어요.", "출국 날짜는 {s}{j:으로} 잡았어요."),
                  ("이 건물은 {w}에 준공되었습니다.", "이 건물은 {s}에 준공되었습니다."), ("{w} 오후에 면접이 있어요.", "{s} 오후에 면접이 있어요.")]
    elif r < 0.55:
        m, d = rng.randint(1, 12), rng.randint(1, 30)
        w, s = f"{m}월 {d}일", f"{month_read(m)} {sino_read(d)} 일"
        frames = [("다음 모임은 {w}{j:이에요}.", "다음 모임은 {s}{j:이에요}."), ("{w}부터 휴가예요.", "{s}부터 휴가예요."), ("택배는 {w}에 도착한대요.", "택배는 {s}에 도착한대요.")]
    elif r < 0.85:
        ap = rng.choice(["오전", "오후", "새벽", "저녁", "밤"])
        h = rng.randint(1, 12)
        mi = rng.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55] + [rng.randint(1, 59)] * 4)
        w = f"{ap} {h}시" + (f" {mi}분" if mi else "")
        s = f"{ap} {native_read(h)} 시" + (f" {sino_read(mi)} 분" if mi else "")
        frames = [("수업은 {w}에 끝나요.", "수업은 {s}에 끝나요."), ("알람을 {w}{j:으로} 맞춰 줘.", "알람을 {s}{j:으로} 맞춰 줘."),
                  ("비행기는 {w}에 도착합니다.", "비행기는 {s}에 도착합니다."), ("{w}까지 와 주세요.", "{s}까지 와 주세요."),
                  ("가게 문은 {w}에 열어요.", "가게 문은 {s}에 열어요."), ("약속 시간이 {w}{j:으로} 바뀌었어요.", "약속 시간이 {s}{j:으로} 바뀌었어요.")]
    else:
        h, mi = rng.randint(1, 23), rng.randint(1, 59)
        w, s = f"{h}시간 {mi}분", f"{native_read(h)} 시간 {sino_read(mi)} 분"
        frames = [("서울에서 {p}까지 {w} 걸렸어요.", "서울에서 {p}까지 {s} 걸렸어요."), ("영화 상영 시간은 {w}입니다.", "영화 상영 시간은 {s}입니다."),
                  ("총 {w} 동안 공부했어요.", "총 {s} 동안 공부했어요.")]
    return fill(rng, frames, w, s, p=rng.choice(PLACES))


def native(rng):
    k = rng.random()
    if k < 0.25:
        n = rng.randint(1, 99)
        frames = [("우리 아버지는 올해 {w}살이세요.", "우리 아버지는 올해 {s} 살이세요."), ("{nm} 씨는 {w}살에 대학을 졸업했어요.", "{nm} 씨는 {s} 살에 대학을 졸업했어요."),
                  ("조카가 이제 {w}살이 됐어요.", "조카가 이제 {s} 살이 됐어요."), ("{w}살 때 처음 피아노를 배웠어요.", "{s} 살 때 처음 피아노를 배웠어요.")]
        return fill(rng, frames, f"{n}", native_read(n), nm=rng.choice(NAMES))
    if k < 0.45:
        n = rng.randint(1, 99)
        frames = [("회의에 {w}명이 왔어요.", "회의에 {s} 명이 왔어요."), ("우리 반 학생은 {w}명입니다.", "우리 반 학생은 {s} 명입니다."),
                  ("{w}명 자리 있나요?", "{s} 명 자리 있나요?"), ("이번 여행에는 {w}명이 같이 가요.", "이번 여행에는 {s} 명이 같이 가요.")]
        return fill(rng, frames, f"{n}", native_read(n))
    if k < 0.8:
        n = rng.randint(1, 60)
        it, cnt = rng.choice(ITEMS)
        frames = [(f"{it} {{w}}{cnt} 주세요.", f"{it} {{s}} {cnt} 주세요."), (f"어제 {it} {{w}}{cnt}{{j:을를}} 샀어요.", f"어제 {it} {{s}} {cnt}{{j:을를}} 샀어요."),
                  (f"냉장고에 {it}{{j:이가}} {{w}}{cnt} 있어요.", f"냉장고에 {it}{{j:이가}} {{s}} {cnt} 있어요.")]
        fw, fs = rng.choice(frames)
        fs_j, fw_j = fs, fw
        for kind in ["을를", "이가"]:
            tag = "{j:%s}" % kind
            base = cnt if kind == "을를" else it
            j = josa(base, kind)
            fs_j, fw_j = fs_j.replace(tag, j), fw_j.replace(tag, j)
        return fw_j.format(w=n), fs_j.format(s=native_read(n))
    n = rng.randint(1, 30)
    frames = [("오늘만 커피를 {w}번 마셨어요.", "오늘만 커피를 {s} 번 마셨어요."), ("이 영화를 {w}번이나 봤어요.", "이 영화를 {s} 번이나 봤어요."),
              ("일주일에 {w}번 운동해요.", "일주일에 {s} 번 운동해요."), ("{w}시간째 기다리고 있어요.", "{s} 시간째 기다리고 있어요."),
              ("{w}번째 줄에 앉으세요.", "{s} 번째 줄에 앉으세요.")]
    s = native_read(n)
    if n == 1:
        s = "첫" if "번째" in "" else s
    return fill(rng, frames, f"{n}", s)


def misc(rng):
    """Sino-Korean numbers with counters, ordinals, percentages, decimals, years: the kind found in news text."""
    k = rng.randint(0, 11)
    if k == 0:
        y = rng.randint(1000, 2030)
        frames = [("{w}년에 그 조약이 체결되었다.", "{s} 년에 그 조약이 체결되었다."), ("이 성당은 {w}년에 지어졌습니다.", "이 성당은 {s} 년에 지어졌습니다."),
                  ("{w}년 이후로 인구가 늘었다.", "{s} 년 이후로 인구가 늘었다.")]
        return fill(rng, frames, str(y), sino_read(y))
    if k == 1:
        p = rng.randint(1, 100)
        frames = [("지지율이 {w}%까지 떨어졌다.", "지지율이 {s} 퍼센트까지 떨어졌다."), ("습도는 {w}%입니다.", "습도는 {s} 퍼센트입니다."),
                  ("응답자의 {w}%가 찬성했다.", "응답자의 {s} 퍼센트가 찬성했다.")]
        return fill(rng, frames, str(p), sino_read(p))
    if k == 2:
        a, b = rng.randint(0, 99), rng.randint(1, 9)
        unit = rng.choice([("킬로미터", "km"), ("미터", "m"), ("킬로그램", "kg"), ("도", "도"), ("센티미터", "cm")])
        w = f"{a}.{b}{unit[1]}" if unit[1] != "도" else f"{a}.{b}도"
        s = f"{sino_read(a) if a else '영'} 점 {sino_read(b)} {unit[0]}"
        frames = [("거리는 약 {w}입니다.", "거리는 약 {s}입니다."), ("측정값은 {w}{j:이에요}.", "측정값은 {s}{j:이에요}.")]
        return fill(rng, frames, w, s)
    if k == 3:
        n = rng.randint(1, 30)
        c = rng.choice(["차", "위", "회", "기", "등", "호선", "장"])
        frames = [(f"{{w}}{c} 회의가 열렸습니다.", f"{{s}} {c} 회의가 열렸습니다."), (f"그는 대회에서 {{w}}{c}{{j:을를}} 차지했다.", f"그는 대회에서 {{s}} {c}{{j:을를}} 차지했다.")]
        fw, fs = rng.choice(frames)
        j = josa(c, "을를")
        return fw.replace("{j:을를}", j).format(w=n), fs.replace("{j:을를}", j).format(s=sino_read(n))
    if k == 4:
        n = rng.randint(100, 999999)
        c = rng.choice(["명", "개", "마리", "대", "가구", "건"])
        w = f"{n:,}{c}"
        s = f"{sino_read(n)} {c}"
        frames = [("이번 행사에 {w}{j:이가} 참가했다.", "이번 행사에 {s}{j:이가} 참가했다."), ("올해만 {w}{j:이가} 새로 등록되었다.", "올해만 {s}{j:이가} 새로 등록되었다."),
                  ("모두 {w}{j:이가} 피해를 입었다.", "모두 {s}{j:이가} 피해를 입었다.")]
        return fill(rng, frames, w, s)
    if k == 5:
        f, r = rng.randint(1, 60), rng.randint(101, 2510)
        w, s = f"{f}층 {r}호", f"{sino_read(f)} 층 {sino_read(r)} 호"
        frames = [("사무실은 {w}{j:이에요}.", "사무실은 {s}{j:이에요}."), ("택배를 {w} 앞에 두세요.", "택배를 {s} 앞에 두세요.")]
        return fill(rng, frames, w, s)
    if k == 6:
        n = rng.randint(1, 9999)
        w, s = f"{n}번 버스", f"{sino_read(n)} 번 버스"
        frames = [("{w}{j:을를} 타면 돼요.", "{s}{j:을를} 타면 돼요."), ("{w}{j:이가} 방금 지나갔어요.", "{s}{j:이가} 방금 지나갔어요.")]
        return fill(rng, frames, w, s)
    if k == 7:
        n = rng.randint(2, 999)
        c = rng.choice(["년간", "개월", "주", "일", "시간", "분", "킬로미터", "미터", "그램", "달러", "유로", "세", "점", "층", "쪽", "회"])
        w = f"{n:,}{c}" if n >= 1000 else f"{n}{c}"
        s = f"{sino_read(n)} {c}"
        frames = [("그는 {w} 동안 연구를 계속했다.", "그는 {s} 동안 연구를 계속했다."), ("기록은 {w}{j:이었다}.", "기록은 {s}{j:이었다}."),
                  ("약 {w} 정도 차이가 난다.", "약 {s} 정도 차이가 난다.")]
        fw, fs = rng.choice(frames)
        j = "이었다" if has_batchim(last_hangul(s)) else "였다"
        return fw.replace("{j:이었다}", j).format(w=w), fs.replace("{j:이었다}", j).format(s=s)
    if k == 8:
        a, b = rng.randint(1, 50), rng.randint(0, 50)
        w, s = f"{a} 대 {b}", f"{sino_read(a)} 대 {sino_read(b) if b else '영'}"
        frames = [("경기는 {w}{j:으로} 끝났다.", "경기는 {s}{j:으로} 끝났다."), ("점수가 {w}{j:이에요}.", "점수가 {s}{j:이에요}.")]
        return fill(rng, frames, w, s)
    if k == 9:
        c = rd(rng, 5)
        w, s = c, dread(c, rng, "공")
        frames = [("우편번호는 {w}입니다.", "우편번호는 {s}입니다."), ("인증번호 {w}{j:을를} 입력하세요.", "인증번호 {s}{j:을를} 입력하세요.")]
        return fill(rng, frames, w, s)
    if k == 10:
        g = [rd(rng, 4) for _ in range(4)]
        w, s = "-".join(g), " ".join(digit_read(x) for x in g)
        frames = [("카드 번호는 {w}입니다.", "카드 번호는 {s}입니다."), ("주문 번호 {w}{j:으로} 조회해 주세요.", "주문 번호 {s}{j:으로} 조회해 주세요.")]
        return fill(rng, frames, w, s)
    n = rng.randint(10, 99999)
    w, s = f"{n:,}", sino_read(n)
    frames = [("이 마을 인구는 약 {w}명이다.", "이 마을 인구는 약 {s} 명이다."), ("관람객 수가 {w}명을 넘었다.", "관람객 수가 {s} 명을 넘었다.")]
    return fill(rng, frames, w, s)


MAKERS = {"phone": (phone, 0.18), "account": (account, 0.18), "amount": (amount, 0.16), "datetime": (datetime, 0.16), "native": (native, 0.14), "misc": (misc, 0.18)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/syn_text.csv")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    bench = {r["text"] for r in csv.DictReader(open(os.path.join(KN, "data/synthetic/metadata.csv"), encoding="utf-8"))}
    bench |= {r["text"] for r in csv.DictReader(open(os.path.join(KN, "data/fleurs_num/metadata.csv"), encoding="utf-8"))}
    cats, weights = list(MAKERS), [MAKERS[c][1] for c in MAKERS]
    rows, seen, dropped = [], set(), 0
    while len(rows) < a.n:
        c = rng.choices(cats, weights)[0]
        w, s = MAKERS[c][0](rng)
        if w in bench:
            dropped += 1
            continue
        if w in seen or re.search(r"[{}]", w + s) or re.search(r"\d", s):
            continue
        seen.add(w)
        rows.append({"id": "syn%05d" % len(rows), "category": c, "text": w, "spoken": s})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["id", "category", "text", "spoken"])
        wr.writeheader()
        wr.writerows(rows)
    from collections import Counter
    print("wrote %d rows, dropped %d identical to the benchmark | %s" % (len(rows), dropped, dict(Counter(r["category"] for r in rows))))
    for r in rng.sample(rows, 12):
        print("  ", r["category"], "|", r["text"], "|", r["spoken"])


if __name__ == "__main__":
    main()
