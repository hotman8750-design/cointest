"""한국 동전 합계 앱의 Streamlit 진입점."""

import csv
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from coin_detector import detect_coins
from coin_detector.diff_game import render_difference_game


SAMPLE_DIR = Path("sample_images/coins")
SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg"]


def sample_image_paths() -> list[Path]:
    """제공된 동전 예제 이미지를 이름순으로 반환한다."""
    return sorted(SAMPLE_DIR.glob("*.png"))


st.set_page_config(page_title="한국 동전 합계", page_icon=":material/paid:")

feature = st.segmented_control(
    "기능 선택",
    ["동전 합계", "틀린 그림 찾기"],
    default="동전 합계",
    key="app_feature",
    width="stretch",
)

if feature == "틀린 그림 찾기":
    st.title("틀린 그림 찾기")
    st.write("전통 영상 처리로 차이를 찾아 표시하는 30초 게임입니다.")
    render_difference_game()
    st.stop()

st.title("한국 동전 합계")
st.write("사진에서 10원·50원·100원·500원을 찾아 합계를 계산합니다.")
st.info(
    "업로드·카메라 사진은 처리를 위해 앱 서버로 전송됩니다. 로컬 실행은 내 PC, "
    "Streamlit Cloud 실행은 Cloud 서버에서 처리합니다. 사진은 메모리에서만 사용하고 "
    "파일·데이터베이스·로그에 저장하거나 외부 비전 API로 보내지 않습니다.",
    icon=":material/privacy_tip:",
)

source = st.segmented_control(
    "사진 가져오기",
    ["예제 사진", "파일 업로드", "카메라 촬영"],
    default="예제 사진",
    required=True,
    key="image_source",
    width="stretch",
)

image_bgr: np.ndarray | None = None
selected_example_name: str | None = None

with st.container(border=True):
    if source == "예제 사진":
        samples = sample_image_paths()
        if not samples:
            st.error(
                "예제 동전 사진을 찾지 못했습니다. sample_images/coins 폴더를 확인해 주세요.",
                icon=":material/error:",
            )
        else:
            sample_names = [path.name for path in samples]
            selected_name = st.selectbox(
                "예제 사진 선택",
                sample_names,
                key="sample_image_name",
            )
            selected_example_name = selected_name
            selected_path = SAMPLE_DIR / selected_name
            image_bgr = cv2.imread(str(selected_path))
            if image_bgr is None:
                st.error("예제 사진을 읽지 못했습니다. 파일을 확인해 주세요.")
            else:
                st.image(
                    selected_path,
                    caption=f"선택한 예제: {selected_name}",
                    alt="분석 전 한국 동전 예제 사진",
                    width="stretch",
                )

    elif source == "파일 업로드":
        uploaded_image = st.file_uploader(
            "동전 사진 업로드",
            type=SUPPORTED_IMAGE_TYPES,
            max_upload_size=10,
            key="uploaded_coin_image",
            help="PNG, JPG, JPEG 한 장을 선택하세요. 앱 서버 메모리에서 처리하고 파일로 저장하지 않습니다.",
        )
        if uploaded_image is None:
            st.caption("PNG, JPG, JPEG 한 장을 최대 10MB까지 업로드할 수 있습니다.")
        else:
            image_bytes = np.frombuffer(uploaded_image.getvalue(), dtype=np.uint8)
            image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            if image_bgr is None:
                st.error("업로드한 파일을 이미지로 읽지 못했습니다. 파일이 손상되지 않았는지 확인해 주세요.")
            else:
                st.image(
                    uploaded_image,
                    caption=f"업로드한 사진: {uploaded_image.name}",
                    alt="분석 전 사용자가 업로드한 동전 사진",
                    width="stretch",
                )

    elif source == "카메라 촬영":
        captured_image = st.camera_input(
            "동전 사진 촬영",
            key="captured_coin_image",
            resolution="720p",
            help="브라우저 카메라 권한을 허용하세요. 사진은 앱 서버 메모리에서 처리하고 파일로 저장하지 않습니다.",
        )
        if captured_image is None:
            st.caption("카메라 권한을 허용하고 촬영 버튼을 누르세요.")
        else:
            image_bytes = np.frombuffer(captured_image.getvalue(), dtype=np.uint8)
            image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
            if image_bgr is None:
                st.error("촬영 사진을 이미지로 읽지 못했습니다. 다시 촬영해 주세요.")
            else:
                st.image(
                    captured_image,
                    caption="방금 촬영한 사진",
                    alt="분석 전 카메라로 촬영한 동전 사진",
                    width="stretch",
                )

if image_bgr is not None:
    with st.spinner("동전 후보와 화종을 분석하고 있습니다."):
        result = detect_coins(image_bgr)

    st.subheader("분석 결과")
    result_rgb = cv2.cvtColor(result.annotated_bgr, cv2.COLOR_BGR2RGB)
    st.image(result_rgb, caption="검출 원과 화종", width="stretch")

    counts = result.counts
    st.dataframe(
        {
            "화종": ["10원", "50원", "100원", "500원"],
            "개수": [counts[10], counts[50], counts[100], counts[500]],
        },
        hide_index=True,
        width="stretch",
    )
    st.metric("합계", f"{result.total_won:,}원")

    with st.expander("처리 중간 마스크"):
        st.image(result.mask, caption="검출 후보 마스크", width="stretch")

    if selected_example_name:
        with (SAMPLE_DIR / "answers.csv").open(
            encoding="utf-8-sig",
            newline="",
        ) as handle:
            expected = next(
                (
                    row
                    for row in csv.DictReader(handle)
                    if row["file"] == selected_example_name
                ),
                None,
            )
        if expected:
            actual_values = [
                counts[10],
                counts[50],
                counts[100],
                counts[500],
                len(result.coins),
                result.total_won,
            ]
            expected_values = [
                int(expected["n_10"]),
                int(expected["n_50"]),
                int(expected["n_100"]),
                int(expected["n_500"]),
                int(expected["count"]),
                int(expected["total_won"]),
            ]
            labels = ["10원", "50원", "100원", "500원", "동전 수", "합계"]
            comparison = [
                actual == expected
                for actual, expected in zip(actual_values, expected_values)
            ]
            st.dataframe(
                {
                    "항목": labels,
                    "실제": actual_values,
                    "정답": expected_values,
                    "일치": ["예" if item else "아니오" for item in comparison],
                },
                hide_index=True,
                width="stretch",
            )
            if all(comparison):
                st.success("예제 정답 6개 항목과 모두 일치합니다.")
            else:
                st.warning("일부 항목이 정답과 다릅니다. 조명과 기준 동전을 다시 확인해 주세요.")
