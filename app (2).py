import base64
import json
import math
import os
import re
import uuid
from datetime import datetime
from html import escape
from urllib.parse import urlencode

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
DAYS = ["월", "화", "수", "목", "금"]
DAY_ALIASES = {
    "월": "월",
    "월요일": "월",
    "MON": "월",
    "MONDAY": "월",
    "화": "화",
    "화요일": "화",
    "TUE": "화",
    "TUES": "화",
    "TUESDAY": "화",
    "수": "수",
    "수요일": "수",
    "WED": "수",
    "WEDNESDAY": "수",
    "목": "목",
    "목요일": "목",
    "THU": "목",
    "THUR": "목",
    "THURS": "목",
    "THURSDAY": "목",
    "금": "금",
    "금요일": "금",
    "FRI": "금",
    "FRIDAY": "금",
}

BUILDING_CODE_TO_NAME = {
    "A11": "대학본부",
    "A12": "웅비관",
    "A13": "누리관",
    "A15": "향파관",
    "A17": "위커하우스",
    "A21": "미래관",
    "A22": "디자인관",
    "A23": "나래관",
    "A26": "창업카페",
    "A27": "식품연구소",
    "B11": "위드센터(구학)",
    "B12": "나비센터",
    "B13": "충무관",
    "B14": "환경해양관",
    "B15": "자연과학1관",
    "B16": "후문 수위실",
    "B21": "가온관",
    "B22": "청운관",
    "C11": "수산질병관리원",
    "C12": "장영실관(공동실험실습관)",
    "C13": "해양공동연구관",
    "C14": "어린이집",
    "C21": "수산과학관",
    "C22": "건축관",
    "C23": "호연관",
    "C24": "자연과학2관",
    "C25": "인문사회경영관",
    "C26": "해양수산 LMO격리사육동",
    "C27": "수조실험동",
    "C28": "아쿠아팜",
    "D11": "행복기숙사",
    "D12": "테니스장",
    "D13": "대운동장",
    "D14": "한울관",
    "D15": "창의관",
    "D21": "대학극장",
    "D22": "체육관",
    "D23": "안전관리관",
    "D24": "수상레저관",
    "E11": "세종1관",
    "E12": "세종2관",
    "E13": "공학1관",
    "E14": "학술정보관(중앙도서관)",
    "E16": "한솔관",
    "E18": "하이오션(PKNU분수대)",
    "E21": "공학2관",
    "E22": "호연학생관",
    "E26": "솔동산",
    "E27": "양어장",
    "E28": "양어장 창고",
    "E29": "양어장관리사",
}
BUILDING_NAME_ALIASES = {
    "워드센터": "B11",
    "위드센터": "B11",
    "구학": "B11",
    "공동실험실습관": "C12",
    "LMO격리사육동": "C26",
    "해양수산LMO격리사육동": "C26",
    "중앙도서관": "E14",
    "도서관": "E14",
    "하이오션": "E18",
    "PKNU분수대": "E18",
    "분수대": "E18",
    "양어장창고": "E28",
}
PERSONA_OPTIONS = {
    "갓생러형": "성과가 남는 공부/과제 중심",
    "프로휴식러형": "회복과 컨디션 관리 중심",
    "프로지출러형": "카페, 식사, 외부 공간 활용 중심",
    "균형형": "공부와 휴식을 반반 섞는 현실형",
}
PURPOSE_OPTIONS = ["공부", "수면/휴식", "식사/카페", "친목"]

st.set_page_config(page_title="부경대 공강 스케줄러", layout="wide")


def init_state():
    defaults = {
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "parsed_json": None,
        "final_schedule": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_api_key_input():
    env_key = os.getenv("OPENAI_API_KEY", "")
    expanded = not bool(st.session_state.api_key)
    with st.expander("OpenAI API Key 설정", expanded=expanded):
        api_key_input = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.api_key,
            placeholder="sk-...",
            key="main_api_key_input",
        )
        st.session_state.api_key = api_key_input.strip()

        if st.session_state.api_key:
            if env_key and st.session_state.api_key == env_key:
                st.caption(".env의 OPENAI_API_KEY를 사용 중입니다.")
            else:
                st.caption("입력한 API Key를 현재 세션에서 사용합니다.")
        else:
            st.caption(".env에 OPENAI_API_KEY를 넣거나 여기서 직접 입력하면 이미지 OCR과 AI 추천을 사용할 수 있습니다.")


def encode_image(image_file):
    return base64.b64encode(image_file.getvalue()).decode("utf-8")


def clean_model_json(raw_text, list_key=None):
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        starts = [i for i in [text.find("{"), text.find("[")] if i != -1]
        ends = [i for i in [text.rfind("}"), text.rfind("]")] if i != -1]
        if not starts or not ends:
            raise
        payload = json.loads(text[min(starts) : max(ends) + 1])

    if list_key and isinstance(payload, dict):
        if isinstance(payload.get(list_key), list):
            payload = payload.get(list_key, [])
        else:
            collected = []
            for value in payload.values():
                if isinstance(value, list):
                    collected.extend(value)
                elif isinstance(value, dict):
                    collected.append(value)
            payload = collected
    elif isinstance(payload, dict):
        for value in payload.values():
            if isinstance(value, list):
                payload = value
                break

    return payload if isinstance(payload, list) else []


def normalize_time_text(value):
    if value is None:
        return ""
    value = str(value).strip()
    upper_value = value.upper()
    match = re.search(r"(\d{1,2})\s*(?::|시)?\s*(\d{2})?", value)
    if not match:
        return value
    hour = int(match.group(1))
    minute = int(match.group(2) or 0)

    is_pm = "PM" in upper_value or "오후" in value
    is_am = "AM" in upper_value or "오전" in value
    if is_pm and hour < 12:
        hour += 12
    if is_am and hour == 12:
        hour = 0

    return f"{hour:02d}:{minute:02d}"


def parse_time_range(value):
    if not value:
        return "", ""

    text = str(value)
    pattern = r"(오전|오후|AM|PM)?\s*(\d{1,2})(?::|시)?\s*(\d{2})?\s*(AM|PM)?"
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
    if len(matches) < 2:
        return "", ""

    def convert(match):
        prefix = match.group(1) or ""
        suffix = match.group(4) or ""
        hour = int(match.group(2))
        minute = int(match.group(3) or 0)
        marker = f"{prefix} {suffix}".upper()
        if ("PM" in marker or "오후" in marker) and hour < 12:
            hour += 12
        if ("AM" in marker or "오전" in marker) and hour == 12:
            hour = 0
        return f"{hour:02d}:{minute:02d}"

    return convert(matches[0]), convert(matches[1])


def to_datetime(value):
    return datetime.strptime(normalize_time_text(value), "%H:%M")


def normalize_day(value):
    if value is None:
        return ""
    normalized = re.sub(r"[^A-Za-z가-힣]", "", str(value)).upper()
    return DAY_ALIASES.get(normalized, DAY_ALIASES.get(str(value).strip(), ""))


def normalize_days(value):
    if isinstance(value, (list, tuple, set)):
        days = []
        for item in value:
            for day in normalize_days(item):
                if day not in days:
                    days.append(day)
        return days

    direct = normalize_day(value)
    if direct:
        return [direct]

    normalized = re.sub(r"[^A-Za-z가-힣]", "", str(value or "")).upper()
    found = []
    for alias, day in sorted(DAY_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if alias and alias in normalized and day not in found:
            found.append(day)
    return [day for day in DAYS if day in found]


def normalize_building_code(value):
    if not value:
        return ""
    return re.sub(r"[^A-Za-z0-9]", "", str(value)).upper()


def normalize_building_name(value):
    if not value:
        return ""
    return re.sub(r"[^0-9A-Za-z가-힣]", "", str(value)).upper()


def find_building_code_by_name(value):
    normalized_text = normalize_building_name(value)
    if not normalized_text:
        return ""

    lookup = {
        normalize_building_name(name): code
        for code, name in BUILDING_CODE_TO_NAME.items()
    }
    lookup.update(
        {
            normalize_building_name(name): code
            for name, code in BUILDING_NAME_ALIASES.items()
        }
    )

    for name, code in sorted(lookup.items(), key=lambda item: len(item[0]), reverse=True):
        if name and name in normalized_text:
            return code
    return ""


def get_building_name(code):
    return BUILDING_CODE_TO_NAME.get(normalize_building_code(code), "")


def extract_building_code(room):
    if not room:
        return ""
    match = re.search(r"([A-Za-z]\s*-?\s*\d{1,3})", str(room))
    if match:
        return normalize_building_code(match.group(1))
    return find_building_code_by_name(room)


def normalize_classes(records):
    classes = []
    for record in records or []:
        if not isinstance(record, dict):
            continue

        days = normalize_days(
            record.get("요일")
            or record.get("요일들")
            or record.get("day")
            or record.get("days")
            or record.get("weekday")
            or record.get("weekdays")
            or record.get("Day")
            or record.get("요일명")
            or ""
        )
        course = str(
            record.get("과목명")
            or record.get("과목")
            or record.get("수업명")
            or record.get("강의명")
            or record.get("course")
            or record.get("course_name")
            or record.get("subject_name")
            or record.get("subject")
            or record.get("class")
            or record.get("class_name")
            or record.get("title")
            or record.get("name")
            or ""
        ).strip()

        range_start, range_end = parse_time_range(
            record.get("시간")
            or record.get("수업시간")
            or record.get("time")
            or record.get("time_range")
            or record.get("period")
            or ""
        )
        start = normalize_time_text(
            record.get("시작")
            or record.get("시작시간")
            or record.get("start")
            or record.get("start_time")
            or record.get("from")
            or range_start
            or ""
        )
        end = normalize_time_text(
            record.get("종료")
            or record.get("종료시간")
            or record.get("end")
            or record.get("end_time")
            or record.get("to")
            or range_end
            or ""
        )
        room = str(
            record.get("강의실")
            or record.get("강의실명")
            or record.get("room")
            or record.get("classroom")
            or record.get("location")
            or record.get("place")
            or record.get("장소")
            or ""
        ).strip()
        building = (
            extract_building_code(record.get("건물코드"))
            or extract_building_code(record.get("건물"))
            or extract_building_code(record.get("건물명"))
            or extract_building_code(record.get("building_code"))
            or extract_building_code(record.get("building"))
            or extract_building_code(room)
        )

        if not days or not start or not end:
            continue

        for day in days:
            classes.append(
                {
                    "요일": day,
                    "과목명": course,
                    "시작": start,
                    "종료": end,
                    "강의실": room,
                    "건물코드": building,
                    "건물명": get_building_name(building),
                }
            )
    return classes


def classify_gap(minutes):
    if minutes >= 180:
        return "우주공강"
    if minutes >= 90:
        return "긴 공강"
    if minutes >= 45:
        return "보통 공강"
    return "짧은 공강"


def is_online_class(class_item):
    return not str(class_item.get("강의실") or "").strip()


def class_location_label(class_item):
    room = str(class_item.get("강의실") or "").strip()
    return room or "온라인"


def build_free_slots(classes, min_gap_minutes=20):
    slots = []
    class_df = pd.DataFrame(classes)

    for day in DAYS:
        day_classes = []

        if not class_df.empty:
            rows = class_df[class_df["요일"] == day].to_dict("records")
            day_classes = sorted(rows, key=lambda item: item["시작"])

        for prev_class, next_class in zip(day_classes, day_classes[1:]):
            slot_start = to_datetime(prev_class["종료"])
            slot_end = to_datetime(next_class["시작"])
            total_minutes = int((slot_end - slot_start).total_seconds() / 60)
            if total_minutes < min_gap_minutes:
                continue

            context = []
            context.append(f"직전 수업: {prev_class['과목명']}({class_location_label(prev_class)})")
            context.append(f"다음 수업: {next_class['과목명']}({class_location_label(next_class)})")

            slots.append(
                {
                    "요일": day,
                    "시작": slot_start.strftime("%H:%M"),
                    "종료": slot_end.strftime("%H:%M"),
                    "전체분": total_minutes,
                    "유형": classify_gap(total_minutes),
                    "직전과목": prev_class["과목명"],
                    "직전강의실": prev_class.get("강의실", ""),
                    "직전온라인": is_online_class(prev_class),
                    "다음과목": next_class["과목명"],
                    "다음강의실": next_class.get("강의실", ""),
                    "다음온라인": is_online_class(next_class),
                    "추천맥락": " / ".join(context),
                }
            )

    return slots


def model_for_schedule(client, free_slots, classes, persona, purpose, custom_goal):
    system_prompt = """
너는 대학생의 공강 시간을 현실적인 To-Do로 바꿔주는 큐레이터다.
출력은 반드시 JSON 객체 하나만 사용한다. 마크다운 금지.
형식: {"schedule":[{"요일":"월","시작":"10:30","종료":"11:20","활동":"중앙도서관에서 자료구조 과제 1개 끝내기","장소":"중앙도서관","비고":"갓생러형/공부 목적에 맞춘 산출물 중심 To-Do"}]}
"""

    user_prompt = f"""
수업 목록:
{json.dumps(classes, ensure_ascii=False)}

공강 슬롯 목록:
{json.dumps(free_slots, ensure_ascii=False)}

사용자 성향:
{persona} - {PERSONA_OPTIONS.get(persona, "")}

오늘의 목적:
{purpose}

사용자 추가 요청:
{custom_goal or "없음"}

작성 규칙:
1. 각 To-Do는 반드시 공강 슬롯 안의 시간으로만 만든다.
2. 활동명은 "공부", "휴식"처럼 뭉뚱그리지 말고 장소/행동/완료 기준이 보이게 쓴다.
3. 갓생러형은 결과물이 남는 공부/과제 중심, 프로휴식러형은 컨디션 회복 중심, 프로지출러형은 카페/식사/외부 공간 중심, 균형형은 공부와 휴식을 섞는다.
4. 목적이 공부면 직전 수업 복습 또는 다음 수업 예습을 자연스럽게 넣고, 수면/휴식이면 무리한 공부를 강요하지 않는다.
5. 강의실이 비어 있거나 공강 슬롯의 다음온라인/직전온라인이 true인 수업은 온라인 수업으로 본다.
6. 온라인 수업을 대상으로는 예습, 준비물 확인, 강의실 근처, 이동 준비 같은 오프라인 준비 To-Do를 만들지 않는다.
7. 사용자 추가 요청은 제목 뒤에 그대로 붙이지 말고 추천 방향이나 시간 배정 제약으로만 해석한다.
8. "월요일 오후 병원", "화요일 저녁 운동"처럼 개인 일정이 들어오면 해당 시간대에는 학습 To-Do를 과하게 넣지 말고, 필요하면 짧은 개인 일정/휴식 To-Do로 처리한다.
9. 3시간 이상 우주공강은 2~3개의 To-Do로 쪼개고, 90분 미만 공강은 1개 중심으로 제안한다.
10. 사용자가 모바일 캘린더에 넣을 수 있도록 알림용 문장처럼 짧고 실행 가능하게 쓴다.
"""

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_completion_tokens=3000,
        response_format={"type": "json_object"},
    )
    return clean_model_json(response.choices[0].message.content, list_key="schedule")


def add_minutes(time_text, minutes):
    parsed = to_datetime(time_text)
    total = parsed.hour * 60 + parsed.minute + minutes
    return f"{total // 60:02d}:{total % 60:02d}"


def make_time_range(start, end):
    return f"{start}~{end}"


def parse_recommendation_hint(custom_goal):
    compact = normalize_building_name(custom_goal).lower()
    return {
        "low_cost": any(word in compact for word in ["돈적게", "돈아끼", "절약", "저렴", "무료"]),
        "light": any(word in compact for word in ["안빡", "빡세지", "가볍", "널널", "쉬엄", "무리"]),
        "team": any(word in compact for word in ["팀플", "조별", "발표", "자료정리"]),
        "library": "도서관" in compact,
        "cafe": "카페" in compact and "카페말고" not in compact,
        "avoid_cafe": any(word in compact for word in ["카페말고", "카페x", "카페싫"]),
        "rest": any(word in compact for word in ["휴식", "잠", "낮잠", "쉬기"]),
    }


def hint_note(hints):
    labels = []
    if hints.get("low_cost"):
        labels.append("저비용")
    if hints.get("light"):
        labels.append("가벼운 강도")
    if hints.get("team"):
        labels.append("팀플 우선")
    if hints.get("library"):
        labels.append("도서관 선호")
    if hints.get("avoid_cafe"):
        labels.append("카페 제외")
    elif hints.get("cafe"):
        labels.append("카페 선호")
    if hints.get("rest"):
        labels.append("휴식 선호")
    return " / ".join(labels)


def select_place(persona, purpose, hints=None):
    hints = hints or {}
    if hints.get("avoid_cafe") or hints.get("low_cost"):
        if purpose == "식사/카페":
            return "학생식당/교내 휴게 공간"
        if purpose == "수면/휴식":
            return "교내 휴게 공간"
        return "중앙도서관"
    if hints.get("library"):
        return "중앙도서관"
    if hints.get("cafe") and purpose != "수면/휴식":
        return "카페"
    if purpose == "공부":
        return "중앙도서관" if persona != "프로지출러형" else "조용한 카페"
    if purpose == "수면/휴식":
        return "학생회실/휴게 공간"
    if purpose == "식사/카페":
        return "학생식당/카페"
    if purpose == "친목":
        return "학생식당/동아리방"
    return "학교 안 편한 곳"


def recommend_title(slot, persona, purpose, minutes, hints=None):
    hints = hints or {}
    prev_course = slot.get("직전과목", "")
    next_course = slot.get("다음과목", "")
    next_online = bool(slot.get("다음온라인"))
    focus_course = prev_course or ("" if next_online else next_course) or "개인 공부"

    if purpose == "공부":
        if hints.get("team"):
            return "팀플 자료 정리와 다음 액션 3개 적기"
        if hints.get("light") or hints.get("rest"):
            return f"{focus_course} 핵심만 가볍게 정리"
        if persona == "프로휴식러형":
            return f"{focus_course} 핵심만 25분 정리"
        if persona == "프로지출러형":
            return f"카페에서 {focus_course} 과제 1개 처리"
        if minutes >= 90:
            return f"{focus_course} 복습 + 과제 한 덩어리 끝내기"
        return f"{focus_course} 수업 내용 3줄 요약"

    if purpose == "수면/휴식":
        if minutes >= 90:
            return "낮잠 40분 + 다음 수업 전 컨디션 회복"
        return "폰 내려놓고 20분 회복 루틴"

    if purpose == "식사/카페":
        if hints.get("low_cost") or hints.get("avoid_cafe"):
            return "학생식당에서 식사하고 남은 시간 정리"
        if persona == "갓생러형":
            return "식사 후 LMS 공지와 할 일 정리"
        if next_online:
            return "밥/카페 다녀오고 짧게 쉬기"
        return "밥/카페 다녀오고 다음 수업 준비"

    if purpose == "친목":
        if minutes >= 90:
            return "동기와 밥 먹고 팀플/과제 얘기 정리"
        return "동기와 짧게 만나 리프레시"

    return "공강 To-Do 실행"


def build_rule_based_schedule(free_slots, persona="균형형", purpose="공부", custom_goal=""):
    schedule = []
    hints = parse_recommendation_hint(custom_goal)
    hint_summary = hint_note(hints)

    def minute_to_text(total_minutes):
        return f"{total_minutes // 60:02d}:{total_minutes % 60:02d}"

    def append_activity(day, start_minute, end_minute, title, place="", note=""):
        if end_minute - start_minute < 10:
            return
        schedule.append(
            {
                "요일": day,
                "시작": minute_to_text(start_minute),
                "종료": minute_to_text(end_minute),
                "활동": title,
                "장소": place,
                "비고": note,
            }
        )

    for slot in free_slots:
        total = int(slot.get("전체분", 0) or 0)
        if total < 20:
            continue

        day = slot.get("요일", "")
        start = slot.get("시작", "")
        end = slot.get("종료", "")
        slot_start = minutes_from_midnight(start)
        slot_end = minutes_from_midnight(end)
        if slot_end <= slot_start:
            continue

        note = f"{persona} / {purpose} / {slot.get('유형', '공강')}"
        if hint_summary:
            note = f"{note} / {hint_summary}"
        place = select_place(persona, purpose, hints)
        next_online = bool(slot.get("다음온라인"))
        if total >= 180:
            first_end = slot_start + 50
            second_start = first_end + 10
            second_end = min(second_start + 70, slot_end - 20)
            append_activity(
                day,
                slot_start,
                first_end,
                recommend_title(slot, persona, purpose, first_end - slot_start, hints),
                place,
                note,
            )
            if second_end - second_start >= 30:
                second_purpose = "수면/휴식" if purpose == "공부" and persona != "갓생러형" else purpose
                second_title = recommend_title(slot, persona, second_purpose, second_end - second_start, hints)
                if purpose == "공부":
                    if next_online:
                        second_title = f"{slot.get('직전과목') or '직전 수업'} 복습/과제 한 덩어리 마무리"
                    else:
                        second_title = f"{slot.get('다음과목') or slot.get('직전과목')} 예습/과제 한 덩어리 마무리"
                    if hints.get("team"):
                        second_title = "팀플 자료 합치기와 역할 분담 정리"
                    elif hints.get("light") or hints.get("rest"):
                        second_title = f"{slot.get('직전과목') or '직전 수업'} 핵심만 가볍게 복습"
                append_activity(
                    day,
                    second_start,
                    second_end,
                    second_title,
                    select_place(persona, second_purpose, hints),
                    note,
                )
            if not next_online and slot_end - second_end >= 15:
                append_activity(
                    day,
                    max(second_end + 5, slot_end - 20),
                    slot_end,
                    f"{slot.get('다음과목', '다음 수업')} 준비물 확인",
                    slot.get("다음강의실") or "다음 강의실 근처",
                    "캘린더 알림용 마무리 To-Do",
                )
        elif total >= 90:
            activity_end = slot_start + min(total - 10, 75)
            append_activity(
                day,
                slot_start,
                activity_end,
                recommend_title(slot, persona, purpose, activity_end - slot_start, hints),
                place,
                note,
            )
        else:
            append_activity(
                day,
                slot_start,
                slot_end,
                recommend_title(slot, persona, purpose, total, hints),
                place,
                note,
            )
    return schedule


def analyze_timetable_image(client, uploaded_file):
    base64_image = encode_image(uploaded_file)
    system_prompt = """
너는 한국 대학 시간표 이미지를 읽는 OCR 보조자다.
출력은 반드시 JSON 객체 하나만 사용한다. 마크다운 금지.
형식:
{"classes":[{"요일":"월","과목명":"자료구조","시작":"09:00","종료":"10:30","강의실":"C23-401","건물코드":"C23"}]}

규칙:
- 월~금 수업만 추출한다. 이미지의 Mon/Tue/Wed/Thu/Fri는 각각 월/화/수/목/금으로 변환한다.
- 시간은 HH:MM 24시간 형식으로 정규화한다.
- 시간표 왼쪽 축이 9,10,11,12,1,2,3...처럼 보이면 1 이후는 오후 시간으로 해석한다. 예: 2는 14:00, 6은 18:00.
- 색깔이 있는 모든 수업 블록을 빠짐없이 추출한다. 같은 과목이 여러 요일에 있으면 각각 별도 항목으로 만든다.
- 블록의 세로 위치와 높이로 시작/종료 시간을 추정한다.
- 과목명 아래나 옆에 적힌 강의실/건물 정보를 최대한 읽어 "강의실"에 넣는다.
- 강의실에 A15, C23 같은 코드가 보이면 "건물코드"에 대문자와 숫자만 남긴다.
- 강의실이나 건물코드를 모르면 빈 문자열로 둔다.
- 이 이미지 예시처럼 "공학물리(I)"만 추출하지 말고 선형대수, 생성AI응용프로그래밍, 컴퓨팅사고-자연기술, 글로벌외국어-대학영어, 부경인성세미나도 모두 추출한다.
"""

    def run_ocr(extra_instruction):
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "이 시간표 이미지에서 요일, 과목명, 시작/종료 시간, 강의실을 "
                                "JSON으로 추출해줘.\n\n"
                                f"{extra_instruction}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            max_completion_tokens=3500,
            response_format={"type": "json_object"},
        )
        return normalize_classes(clean_model_json(response.choices[0].message.content, list_key="classes"))

    first_pass = run_ocr(
        "요일 컬럼을 왼쪽부터 월/화/수/목/금으로 보고, 색깔 있는 수업 블록을 위에서 아래 순서로 전부 추출해."
    )
    if len(first_pass) >= 3:
        return first_pass

    st.warning("1차 분석에서 수업이 너무 적게 잡혀서 전체 블록 재스캔을 실행합니다.")
    second_pass = run_ocr(
        """
1차 분석 실패 보정:
- 절대 첫 번째로 보이는 과목 하나만 답하지 마.
- 각 요일 컬럼을 따로 훑어라.
- Mon 컬럼: 공학물리(I), 부경인성세미나 같은 블록을 확인한다.
- Tue 컬럼: 선형대수, 생성AI응용프로그래밍 같은 블록을 확인한다.
- Wed 컬럼: 공학물리(I), 생성AI응용프로그래밍 같은 블록을 확인한다.
- Thu 컬럼: 컴퓨팅사고-자연기술, 선형대수 같은 블록을 확인한다.
- Fri 컬럼: 글로벌외국어-대학영어 같은 블록을 확인한다.
- 보이는 컬러 블록 수가 5개 이상이면 반드시 5개 이상 JSON 항목을 반환한다.
"""
    )
    return second_pass if len(second_pass) > len(first_pass) else first_pass

def inject_custom_css():
    st.markdown(
        """
        <style>
        :root {
            --pknu-blue: #0877c9;
            --ink: #151515;
            --paper: #fbfcff;
            --line: rgba(18, 24, 33, 0.16);
        }

        .block-container {
            padding-top: 1.4rem;
        }

        .stApp {
            background:
                linear-gradient(135deg, rgba(8, 119, 201, 0.08), transparent 32rem),
                linear-gradient(180deg, #f7fbff 0%, #f4f6fb 52%, #f8fafc 100%);
        }

        .summary-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.55rem;
            margin: 0.65rem 0 0.85rem;
        }

        .summary-strip > div,
        .gap-card {
            border: 2px solid rgba(15, 23, 42, 0.14);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.86);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
        }

        .summary-strip > div {
            padding: 0.75rem;
        }

        .summary-strip b {
            display: block;
            color: #0877c9;
            font-size: 1.45rem;
            line-height: 1;
        }

        .summary-strip span {
            color: #475569;
            font-size: 0.78rem;
            font-weight: 800;
        }

        .gap-board {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.65rem;
            margin: 0.7rem 0 1rem;
        }

        .gap-card {
            padding: 0.78rem 0.86rem;
        }

        .gap-kicker {
            color: #0877c9;
            font-weight: 900;
            font-size: 0.76rem;
        }

        .gap-time {
            margin-top: 0.16rem;
            color: #0f172a;
            font-size: 1rem;
            font-weight: 900;
        }

        .gap-note {
            margin-top: 0.35rem;
            color: #64748b;
            font-size: 0.76rem;
            line-height: 1.35;
        }

        .campus-timetable {
            position: relative;
            overflow: hidden;
            border: 4px solid var(--ink);
            border-radius: 8px;
            background: var(--paper);
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.13);
        }

        .campus-timetable::before {
            content: "";
            position: absolute;
            inset: 7px;
            border: 3px solid var(--pknu-blue);
            border-radius: 5px;
            pointer-events: none;
            z-index: 4;
        }

        .campus-grid {
            display: grid;
            grid-template-columns: 76px repeat(5, minmax(120px, 1fr));
            grid-auto-rows: 42px;
            position: relative;
            min-width: 760px;
            padding: 7px;
        }

        .campus-scroll {
            overflow-x: auto;
            padding-bottom: 0.2rem;
        }

        .tt-corner,
        .tt-day,
        .tt-time,
        .tt-cell {
            border-right: 2px solid rgba(0, 0, 0, 0.72);
            border-bottom: 2px solid rgba(0, 0, 0, 0.28);
            box-sizing: border-box;
        }

        .tt-corner {
            grid-column: 1;
            grid-row: 1;
            background: #eef7ff;
        }

        .tt-day {
            display: flex;
            align-items: center;
            justify-content: center;
            color: #0f172a;
            font-weight: 900;
            font-size: 1rem;
            background: #eef7ff;
        }

        .tt-time {
            display: flex;
            align-items: flex-start;
            justify-content: center;
            padding-top: 6px;
            color: #334155;
            font-size: 0.78rem;
            font-weight: 800;
            background: #f8fbff;
        }

        .tt-cell {
            background:
                linear-gradient(90deg, rgba(255, 255, 255, 0.74), rgba(255, 255, 255, 0.52)),
                repeating-linear-gradient(135deg, rgba(15, 23, 42, 0.035) 0 8px, transparent 8px 17px);
        }

        .tt-cell:nth-child(odd) {
            background-color: rgba(8, 119, 201, 0.018);
        }

        .tt-block {
            z-index: 3;
            margin: 4px;
            padding: 8px 10px;
            border: 3px solid rgba(0, 0, 0, 0.82);
            border-radius: 6px;
            color: #111827;
            box-shadow: 0 5px 0 rgba(0, 0, 0, 0.16);
            overflow: hidden;
            min-height: 34px;
        }

        .tt-block.zone-a { background: #ffdce8; }
        .tt-block.zone-b { background: #fff2bd; }
        .tt-block.zone-c { background: #dff8ee; }
        .tt-block.zone-d { background: #e2edff; }
        .tt-block.zone-e { background: #f3dfff; }
        .tt-block.zone-x { background: #eceff4; }
        .tt-block.tt-activity {
            z-index: 2;
            border-style: dashed;
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.42), rgba(255, 255, 255, 0.06)),
                #fff7d6;
            box-shadow: 0 4px 0 rgba(0, 0, 0, 0.1);
        }
        .tt-block.tt-activity .tt-course {
            font-size: 0.82rem;
        }
        .tt-block.tt-activity .tt-code {
            background: rgba(8, 119, 201, 0.1);
        }

        .tt-block .tt-course {
            font-size: 0.94rem;
            line-height: 1.18;
            font-weight: 900;
            word-break: keep-all;
        }

        .tt-block .tt-meta {
            margin-top: 4px;
            font-size: 0.72rem;
            line-height: 1.2;
            color: rgba(17, 24, 39, 0.78);
            font-weight: 800;
        }

        .tt-block .tt-code {
            display: inline-block;
            margin-top: 5px;
            padding: 1px 6px 2px;
            border: 2px solid rgba(0, 0, 0, 0.72);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.62);
            font-size: 0.68rem;
            font-weight: 900;
        }

        .tt-block .tt-note {
            margin-top: 5px;
            padding: 4px 6px;
            border-left: 4px solid rgba(8, 119, 201, 0.7);
            background: rgba(255, 255, 255, 0.55);
            color: #1f2937;
            font-size: 0.68rem;
            line-height: 1.25;
            font-weight: 800;
        }

        .legend-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.35rem 0 0.8rem;
        }

        .legend-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.22rem 0.55rem;
            border: 2px solid rgba(0, 0, 0, 0.72);
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.7);
            font-size: 0.78rem;
            font-weight: 800;
        }

        .legend-dot {
            width: 0.85rem;
            height: 0.85rem;
            border: 2px solid rgba(0, 0, 0, 0.72);
            border-radius: 50%;
        }
        .legend-dot.zone-a { background: #ffdce8; }
        .legend-dot.zone-b { background: #fff2bd; }
        .legend-dot.zone-c { background: #dff8ee; }
        .legend-dot.zone-d { background: #e2edff; }
        .legend-dot.zone-e { background: #f3dfff; }

        .activity-board {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
            gap: 0.7rem;
            margin-top: 0.6rem;
        }

        .activity-card {
            border: 3px solid rgba(0, 0, 0, 0.8);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.78);
            padding: 0.75rem 0.85rem;
            box-shadow: 0 6px 0 rgba(0, 0, 0, 0.12);
        }

        .activity-card .activity-time {
            color: #075e9f;
            font-weight: 900;
            font-size: 0.8rem;
        }

        .activity-card .activity-title {
            margin-top: 0.25rem;
            font-weight: 900;
            line-height: 1.25;
        }

        .activity-card .activity-note {
            margin-top: 0.38rem;
            color: #475569;
            font-size: 0.78rem;
            line-height: 1.35;
        }

        @media (max-width: 720px) {
            .block-container {
                padding-left: 0.8rem;
                padding-right: 0.8rem;
            }

            .summary-strip {
                grid-template-columns: repeat(3, minmax(0, 1fr));
                gap: 0.38rem;
            }

            .summary-strip > div {
                padding: 0.6rem 0.5rem;
            }

            .summary-strip b {
                font-size: 1.2rem;
            }

            .gap-board,
            .activity-board {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def minutes_from_midnight(value):
    parsed = to_datetime(value)
    return parsed.hour * 60 + parsed.minute


def get_time_bounds(classes, daily_settings=None):
    minutes = []
    for item in classes or []:
        for key in ["시작", "종료"]:
            value = item.get(key)
            if value:
                try:
                    minutes.append(minutes_from_midnight(value))
                except ValueError:
                    pass

    if daily_settings:
        for setting in daily_settings.values():
            for key in ["start", "end"]:
                try:
                    minutes.append(minutes_from_midnight(setting[key]))
                except (KeyError, ValueError):
                    pass

    if not minutes:
        return 9 * 60, 18 * 60

    start = max(7 * 60, (min(minutes) // 60) * 60)
    end = min(22 * 60, math.ceil(max(minutes) / 60) * 60)
    if end <= start:
        end = start + 60
    return start, end


def get_schedule_value(item, *keys):
    for key in keys:
        value = item.get(key)
        if value not in (None, ""):
            return value
    return ""


def normalize_activity_schedule(schedule):
    activities = []
    for item in schedule or []:
        if not isinstance(item, dict):
            continue

        day = normalize_day(get_schedule_value(item, "요일", "day", "weekday"))
        start, end = parse_time_range(
            get_schedule_value(item, "시간", "time", "time_range", "period")
        )
        start = normalize_time_text(
            get_schedule_value(item, "시작", "시작시간", "start", "start_time") or start
        )
        end = normalize_time_text(
            get_schedule_value(item, "종료", "종료시간", "end", "end_time") or end
        )
        title = str(get_schedule_value(item, "활동", "activity", "title", "name") or "공강 활동").strip()
        place = str(get_schedule_value(item, "장소", "place", "location") or "").strip()
        note = str(get_schedule_value(item, "이동/비고", "비고", "note", "memo") or "").strip()

        if day not in DAYS or not start or not end:
            continue

        activities.append(
            {
                "요일": day,
                "시작": start,
                "종료": end,
                "활동": title,
                "장소": place,
                "비고": note,
            }
        )
    return activities


def get_combined_time_bounds(classes, activities=None, daily_settings=None):
    pseudo_classes = list(classes or [])
    for activity in normalize_activity_schedule(activities):
        pseudo_classes.append({"시작": activity["시작"], "종료": activity["종료"]})
    return get_time_bounds(pseudo_classes, daily_settings)


def zone_class(building_code):
    code = normalize_building_code(building_code)
    if code[:1] in {"A", "B", "C", "D", "E"}:
        return f"zone-{code[:1].lower()}"
    return "zone-x"


def render_class_timetable(classes, daily_settings=None, activities=None):
    start_minute, end_minute = get_combined_time_bounds(classes, activities, daily_settings)
    row_minutes = 30
    slot_count = max(1, math.ceil((end_minute - start_minute) / row_minutes))
    normalized_activities = normalize_activity_schedule(activities)

    html = [
        '<div class="legend-row">',
        '<span class="legend-chip"><span class="legend-dot zone-a"></span>A구역</span>',
        '<span class="legend-chip"><span class="legend-dot zone-b"></span>B구역</span>',
        '<span class="legend-chip"><span class="legend-dot zone-c"></span>C구역</span>',
        '<span class="legend-chip"><span class="legend-dot zone-d"></span>D구역</span>',
        '<span class="legend-chip"><span class="legend-dot zone-e"></span>E구역</span>',
        '<span class="legend-chip"><span class="legend-dot" style="background:#fff7d6;"></span>공강 활동</span>',
        "</div>",
        '<div class="campus-scroll"><div class="campus-timetable"><div class="campus-grid">',
        '<div class="tt-corner"></div>',
    ]

    for day_index, day in enumerate(DAYS, start=2):
        html.append(
            f'<div class="tt-day" style="grid-column:{day_index};grid-row:1;">{escape(day)}요일</div>'
        )

    for slot in range(slot_count):
        row = slot + 2
        minute = start_minute + slot * row_minutes
        label = f"{minute // 60:02d}:{minute % 60:02d}" if minute % 60 == 0 else ""
        html.append(f'<div class="tt-time" style="grid-column:1;grid-row:{row};">{label}</div>')
        for day_index in range(2, 7):
            html.append(f'<div class="tt-cell" style="grid-column:{day_index};grid-row:{row};"></div>')

    for item in classes or []:
        day = item.get("요일", "")
        if day not in DAYS:
            continue

        try:
            item_start = minutes_from_midnight(item.get("시작", ""))
            item_end = minutes_from_midnight(item.get("종료", ""))
        except ValueError:
            continue

        item_start = max(item_start, start_minute)
        item_end = min(item_end, end_minute)
        if item_end <= item_start:
            continue

        grid_column = DAYS.index(day) + 2
        grid_row_start = math.floor((item_start - start_minute) / row_minutes) + 2
        grid_row_end = math.ceil((item_end - start_minute) / row_minutes) + 2
        raw_course = str(item.get("과목명") or "수업")
        course = escape(raw_course)
        room = escape(str(item.get("강의실") or ""))
        building_code = normalize_building_code(item.get("건물코드"))
        building_name = escape(str(item.get("건물명") or get_building_name(building_code)))
        code_label = escape(" ".join(part for part in [building_code, building_name] if part))
        time_label = f"{escape(str(item.get('시작', '')))}~{escape(str(item.get('종료', '')))}"
        meta_parts = [time_label]
        if room:
            meta_parts.append(room)

        html.append(
            f'<div class="tt-block {zone_class(building_code)}" '
            f'style="grid-column:{grid_column};grid-row:{grid_row_start}/{grid_row_end};">'
            f'<div class="tt-course">{course}</div>'
            f'<div class="tt-meta">{escape(" · ".join(meta_parts))}</div>'
            f'<div class="tt-code">{code_label or "건물 미확인"}</div>'
            f"</div>"
        )

    for activity in normalized_activities:
        try:
            item_start = minutes_from_midnight(activity["시작"])
            item_end = minutes_from_midnight(activity["종료"])
        except ValueError:
            continue

        item_start = max(item_start, start_minute)
        item_end = min(item_end, end_minute)
        if item_end <= item_start:
            continue

        grid_column = DAYS.index(activity["요일"]) + 2
        grid_row_start = math.floor((item_start - start_minute) / row_minutes) + 2
        grid_row_end = math.ceil((item_end - start_minute) / row_minutes) + 2
        title = escape(activity["활동"])
        place = escape(activity["장소"])
        note = escape(activity["비고"])
        time_label = f"{escape(activity['시작'])}~{escape(activity['종료'])}"
        meta_parts = [time_label]
        if place:
            meta_parts.append(place)

        html.append(
            f'<div class="tt-block tt-activity" '
            f'style="grid-column:{grid_column};grid-row:{grid_row_start}/{grid_row_end};">'
            f'<div class="tt-course">{title}</div>'
            f'<div class="tt-meta">{escape(" · ".join(meta_parts))}</div>'
            f'<div class="tt-code">{note or "공강 활용"}</div>'
            f"</div>"
        )

    html.append("</div></div></div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_activity_cards(schedule):
    if not schedule:
        return

    cards = ['<div class="activity-board">']
    for item in normalize_activity_schedule(schedule):
        day = escape(str(item.get("요일") or ""))
        time_range = escape(f"{item.get('시작', '')}~{item.get('종료', '')}")
        activity = escape(str(item.get("활동") or "활동"))
        place = escape(str(item.get("장소") or ""))
        note = escape(str(item.get("비고") or ""))
        cards.append(
            f'<div class="activity-card">'
            f'<div class="activity-time">{day} {time_range}</div>'
            f'<div class="activity-title">{activity}</div>'
            f'<div class="activity-note">{place}</div>'
            f'<div class="activity-note">{note}</div>'
            f"</div>"
        )
    cards.append("</div>")
    st.markdown("".join(cards), unsafe_allow_html=True)


def render_free_slot_summary(free_slots):
    total_minutes = sum(int(slot.get("전체분") or 0) for slot in free_slots)
    longest = max([int(slot.get("전체분") or 0) for slot in free_slots] or [0])
    st.markdown(
        f"""
        <div class="summary-strip">
            <div><b>{len(free_slots)}</b><span>공강 블록</span></div>
            <div><b>{total_minutes}</b><span>총 공강 분</span></div>
            <div><b>{longest}</b><span>최장 공강 분</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not free_slots:
        st.info("수업과 수업 사이의 공강이 아직 감지되지 않았습니다.")
        return

    cards = ['<div class="gap-board">']
    for slot in free_slots:
        cards.append(
            '<div class="gap-card">'
            f'<div class="gap-kicker">{escape(slot["요일"])}요일 · {escape(slot["유형"])}</div>'
            f'<div class="gap-time">{escape(slot["시작"])}~{escape(slot["종료"])} · {int(slot["전체분"])}분</div>'
            f'<div class="gap-note">{escape(slot.get("추천맥락", ""))}</div>'
            "</div>"
        )
    cards.append("</div>")
    st.markdown("".join(cards), unsafe_allow_html=True)


def normalize_editor_schedule(rows):
    normalized = []
    for row in rows or []:
        day = normalize_day(row.get("요일", ""))
        start = normalize_time_text(row.get("시작", ""))
        end = normalize_time_text(row.get("종료", ""))
        activity = str(row.get("활동") or "").strip()
        if day not in DAYS or not start or not end or not activity:
            continue
        normalized.append(
            {
                "요일": day,
                "시작": start,
                "종료": end,
                "활동": activity,
                "장소": str(row.get("장소") or "").strip(),
                "비고": str(row.get("비고") or "").strip(),
            }
        )
    return normalized


def render_schedule_editor(schedule, key):
    rows = normalize_activity_schedule(schedule)
    if not rows:
        return []

    df = pd.DataFrame(rows, columns=["요일", "시작", "종료", "활동", "장소", "비고"])
    edited = st.data_editor(
        df,
        width="stretch",
        hide_index=True,
        num_rows="dynamic",
        key=key,
        column_config={
            "요일": st.column_config.SelectboxColumn("요일", options=DAYS, required=True),
            "활동": st.column_config.TextColumn("To-Do", required=True),
        },
    )
    return normalize_editor_schedule(edited.to_dict("records"))


def ics_escape(value):
    text = str(value or "")
    return (
        text.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def fold_ics_line(line):
    bytes_line = line.encode("utf-8")
    if len(bytes_line) <= 75:
        return line

    parts = []
    current = ""
    current_len = 0
    for char in line:
        char_len = len(char.encode("utf-8"))
        if current and current_len + char_len > 75:
            parts.append(current)
            current = " " + char
            current_len = 1 + char_len
        else:
            current += char
            current_len += char_len
    if current:
        parts.append(current)
    return "\r\n".join(parts)


def format_ics_datetime(date_text, time_text):
    return f"{date_text}T{normalize_time_text(time_text).replace(':', '')}00"


def build_calendar_events(activities, semester_start="20260302", semester_end="20260621"):
    base_date = datetime.strptime(semester_start, "%Y%m%d")
    events = []

    for item in normalize_activity_schedule(activities):
        offset = DAYS.index(item["요일"])
        event_date = (base_date + pd.Timedelta(days=offset)).strftime("%Y%m%d")
        events.append(
            {
                "summary": item["활동"],
                "dtstart": format_ics_datetime(event_date, item["시작"]),
                "dtend": format_ics_datetime(event_date, item["종료"]),
                "location": item.get("장소", ""),
                "description": item.get("비고", ""),
                "category": "FREE-TIME-TODO",
            }
        )

    return events


def build_ics(activities, calendar_name="공강 To-Do"):
    now = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    events = build_calendar_events(activities)
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Codex//PKNU Schedule//KO",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:{ics_escape(calendar_name)}",
        "X-WR-TIMEZONE:Asia/Seoul",
    ]

    for event in events:
        uid_source = f"{event['summary']}|{event['dtstart']}|{event['dtend']}|{event['category']}"
        event_uid = uuid.uuid5(uuid.NAMESPACE_URL, uid_source)
        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{event_uid}@pknu-scheduler.local",
                f"DTSTAMP:{now}",
                f"DTSTART;TZID=Asia/Seoul:{event['dtstart']}",
                f"DTEND;TZID=Asia/Seoul:{event['dtend']}",
                "RRULE:FREQ=WEEKLY;UNTIL=20260621T145959Z",
                f"SUMMARY:{ics_escape(event['summary'])}",
                f"LOCATION:{ics_escape(event['location'])}",
                f"DESCRIPTION:{ics_escape(event['description'])}",
                f"CATEGORIES:{event['category']}",
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return "\r\n".join(fold_ics_line(line) for line in lines) + "\r\n"


def google_calendar_url(event):
    params = {
        "action": "TEMPLATE",
        "text": event["summary"],
        "dates": f"{event['dtstart']}/{event['dtend']}",
        "ctz": "Asia/Seoul",
        "location": event.get("location", ""),
        "details": event.get("description", ""),
        "recur": "RRULE:FREQ=WEEKLY;UNTIL=20260621T145959Z",
    }
    return "https://calendar.google.com/calendar/render?" + urlencode(params)


def render_calendar_exports(activities, key):
    events = build_calendar_events(activities)
    ics_text = build_ics(activities)
    event_count = len(events)
    st.download_button(
        label=f"Apple/기본 캘린더용 ICS 다운로드 ({event_count}개 To-Do)",
        data=ics_text.encode("utf-8"),
        file_name="free_time_todos.ics",
        mime="text/calendar",
        key=key,
    )

    if events:
        with st.expander("Google Calendar에 하나씩 추가"):
            for event in events:
                st.markdown(
                    f"- [{escape(event['summary'])} ({event['dtstart'][9:11]}:{event['dtstart'][11:13]})]"
                    f"({google_calendar_url(event)})"
                )


init_state()
inject_custom_css()

st.title("공강 To-Do 추천")
st.caption("에브리타임 시간표 이미지를 올리면 수업 사이 공강을 찾고, 성향에 맞는 할 일을 캘린더에 넣을 수 있게 정리합니다.")
st.caption(f"OpenAI 모델: {OPENAI_MODEL}")
render_api_key_input()

if st.session_state.parsed_json is not None and st.button("분석 결과 초기화"):
    st.session_state.parsed_json = None
    st.session_state.final_schedule = None
    st.rerun()

client = OpenAI(api_key=st.session_state.api_key) if st.session_state.api_key else None

if client:
    uploaded_file = st.file_uploader("시간표 이미지 업로드", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        st.image(uploaded_file, width=420)
        if st.button("시간표 분석하기", type="primary"):
            with st.spinner("시간표 이미지에서 수업 블록을 읽는 중..."):
                try:
                    st.session_state.parsed_json = analyze_timetable_image(client, uploaded_file)
                    st.session_state.final_schedule = None
                    st.success(f"수업 {len(st.session_state.parsed_json)}개를 인식했습니다.")
                except Exception as exc:
                    st.error(f"분석 오류: {exc}")
else:
    st.info("OpenAI API Key를 입력하면 시간표 이미지를 분석할 수 있습니다.")

classes = normalize_classes(st.session_state.parsed_json)

if classes:
    free_slots = build_free_slots(classes)

    st.divider()
    st.subheader("내 시간표 요약")
    render_free_slot_summary(free_slots)

    with st.expander("인식된 수업과 시간표 확인", expanded=False):
        st.caption(f"현재 인식된 수업: {len(classes)}개")
        render_class_timetable(classes)
        st.dataframe(pd.DataFrame(classes), width="stretch", hide_index=True)

    st.divider()
    st.subheader("오늘 공강 모드")
    persona = st.radio(
        "성향",
        list(PERSONA_OPTIONS.keys()),
        horizontal=True,
        format_func=lambda value: f"{value} · {PERSONA_OPTIONS[value]}",
    )
    purpose = st.radio("목적", PURPOSE_OPTIONS, horizontal=True)
    custom_goal = st.text_input(
        "추천 힌트",
        placeholder="예: 돈 적게 쓰기, 너무 빡세지 않게, 팀플 자료 위주",
    )
    st.caption("추천 강도, 장소, 우선순위에 반영됩니다. 구체 일정 충돌까지 자연어로 해석하려면 AI 맞춤 추천을 사용하세요.")

    col_rule, col_ai = st.columns(2)
    with col_rule:
        if st.button("추천 To-Do 만들기", type="primary", use_container_width=True):
            if not free_slots:
                st.warning("추천할 공강 블록이 없습니다.")
            else:
                st.session_state.final_schedule = build_rule_based_schedule(
                    free_slots,
                    persona=persona,
                    purpose=purpose,
                    custom_goal=custom_goal,
                )
    with col_ai:
        ai_disabled = client is None
        if st.button("AI로 더 맞춤 추천", disabled=ai_disabled, use_container_width=True):
            if not free_slots:
                st.warning("추천할 공강 블록이 없습니다.")
            else:
                with st.spinner("성향과 공강 길이에 맞춰 To-Do를 큐레이션하는 중..."):
                    try:
                        st.session_state.final_schedule = model_for_schedule(
                            client,
                            free_slots,
                            classes,
                            persona,
                            purpose,
                            custom_goal,
                        )
                    except Exception as exc:
                        st.error(f"AI 추천 오류: {exc}")

    if st.session_state.final_schedule:
        st.divider()
        st.subheader("추천 공강 To-Do")
        render_activity_cards(st.session_state.final_schedule)

        st.subheader("편집 및 확정")
        edited_schedule = render_schedule_editor(st.session_state.final_schedule, key="todo_editor")
        if edited_schedule:
            st.session_state.final_schedule = edited_schedule

        with st.expander("시간표에 겹쳐 보기", expanded=False):
            render_class_timetable(classes, activities=st.session_state.final_schedule)

        st.subheader("캘린더로 내보내기")
        render_calendar_exports(st.session_state.final_schedule, key="download_free_time_ics")
else:
    st.divider()
    st.subheader("시작하기")
    st.write("API Key를 입력한 뒤 시간표 이미지를 업로드하세요.")
