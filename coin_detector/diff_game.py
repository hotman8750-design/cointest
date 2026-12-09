from __future__ import annotations

import base64
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

from coin_detector.diff_detector import (
    DifferenceBox,
    detect_differences,
    find_clicked_box,
    map_point_to_reference,
    map_reference_box,
)


SAMPLE_DIFF_DIR = Path("sample_images/diff")
GAME_DURATION_SECONDS = 30
CLICK_TOLERANCE_PX = 10
COMPONENT_KEY = "difference_game_board"
GAME_STATE_KEY = "difference_game_state"


_GAME_BOARD = st.components.v2.component(
    "difference_game_board",
    html='<div id="difference-game-board"></div>',
    js="""\
export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const root = parentElement.querySelector("#difference-game-board")
  if (!root) return
  if (data === null || typeof data === "undefined") {
    root.textContent = "게임 그림 데이터를 불러오지 못했습니다."
    return
  }

  let payload = data
  if (typeof payload === "string") {
    try {
      payload = JSON.parse(payload)
    } catch {
      root.textContent = "게임 그림 데이터를 해석하지 못했습니다."
      return
    }
  }
  if (typeof payload !== "object" || payload === null || Array.isArray(payload)) {
    root.textContent = "게임 그림 데이터 형식이 올바르지 않습니다."
    return
  }

  root.replaceChildren()
  const grid = document.createElement("div")
  grid.style.display = "grid"
  grid.style.gridTemplateColumns = "repeat(2, minmax(0, 1fr))"
  grid.style.gap = "0.75rem"
  root.appendChild(grid)

  for (const side of ["a", "b"]) {
    const card = document.createElement("section")
    const heading = document.createElement("p")
    heading.textContent = side === "a" ? "그림 A" : "그림 B"
    heading.style.fontWeight = "600"
    card.appendChild(heading)

    const surface = document.createElement("button")
    surface.type = "button"
    surface.disabled = !payload.active
    surface.setAttribute(
      "aria-label",
      `${side === "a" ? "그림 A" : "그림 B"}에서 차이 찾기`,
    )
    surface.style.position = "relative"
    surface.style.display = "block"
    surface.style.width = "100%"
    surface.style.padding = "0"
    surface.style.border = "0"
    surface.style.background = "transparent"
    surface.style.cursor = payload.active ? "crosshair" : "default"
    const image = document.createElement("img")
    image.src = `data:image/jpeg;base64,${payload[`image_${side}`]}`
    image.alt = side === "a" ? "차이 찾기 기준 그림 A" : "차이 찾기 비교 그림 B"
    image.style.display = "block"
    image.style.width = "100%"
    image.style.height = "auto"
    surface.appendChild(image)

    const boxes = payload[`boxes_${side}`]
    if (!Array.isArray(boxes)) {
      const error = document.createElement("p")
      error.textContent = "게임 영역 데이터를 불러오지 못했습니다."
      root.appendChild(error)
      return
    }
    for (let index = 0; index < boxes.length; index += 1) {
      const found = payload.found.includes(index)
      if (!found && !payload.reveal) continue

      const box = boxes[index]
      const marker = document.createElement("div")
      marker.setAttribute("aria-hidden", "true")
      marker.style.position = "absolute"
      marker.style.left = `${(box.x / payload.width) * 100}%`
      marker.style.top = `${(box.y / payload.height) * 100}%`
      marker.style.width = `${(box.width / payload.width) * 100}%`
      marker.style.height = `${(box.height / payload.height) * 100}%`
      marker.style.boxSizing = "border-box"
      marker.style.border = `3px solid ${found ? "#16803c" : "#c5221f"}`
      marker.style.background = found
        ? "rgba(22, 128, 60, 0.16)"
        : "rgba(197, 34, 31, 0.16)"
      marker.style.pointerEvents = "none"

      const label = document.createElement("span")
      label.textContent = found ? `찾은 차이 ${index + 1}` : `정답 ${index + 1}`
      label.style.position = "absolute"
      label.style.left = "0"
      label.style.top = "0"
      label.style.padding = "0.1rem 0.25rem"
      label.style.color = "#ffffff"
      label.style.background = found ? "#16803c" : "#c5221f"
      label.style.fontSize = "0.75rem"
      marker.appendChild(label)
      surface.appendChild(marker)
    }

    surface.addEventListener("click", (event) => {
      if (
        !payload.active
        || Date.now() >= payload.deadline_ms
        || event.detail === 0
      ) {
        return
      }
      const rect = surface.getBoundingClientRect()
      if (rect.width <= 0 || rect.height <= 0) return
      setTriggerValue("click", {
        side,
        x: ((event.clientX - rect.left) / rect.width) * payload.width,
        y: ((event.clientY - rect.top) / rect.height) * payload.height,
      })
    })

    card.appendChild(surface)
    grid.appendChild(card)
  }
}
""",
)


def _encode_preview(image: np.ndarray) -> str:
    height, width = image.shape[:2]
    scale = min(640 / width, 480 / height, 1)
    if scale < 1:
        image = cv2.resize(
            image,
            (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    success, encoded = cv2.imencode(
        ".jpg",
        image,
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )
    if not success:
        raise ValueError("예제 그림을 브라우저에 표시할 수 없습니다.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _new_game_state(pair: str) -> dict[str, Any]:
    return {
        "pair": pair,
        "deadline": None,
        "finished": False,
        "found": [],
        "feedback": None,
    }


def _start_game() -> None:
    game = st.session_state[GAME_STATE_KEY]
    game["deadline"] = time.time() + GAME_DURATION_SECONDS
    game["finished"] = False
    game["found"] = []
    game["feedback"] = None


def _process_click(game: dict[str, Any], click: Any) -> None:
    if game["finished"] or game["deadline"] is None:
        game["feedback"] = ("info", "먼저 게임을 시작해 주세요.")
        return
    if time.time() >= game["deadline"]:
        game["deadline"] = None
        game["finished"] = True
        game["feedback"] = ("warning", "시간이 끝났습니다. 정답을 표시합니다.")
        return
    if not isinstance(click, dict):
        game["feedback"] = ("error", "클릭 좌표를 읽지 못했습니다.")
        return

    side = click.get("side")
    x = click.get("x")
    y = click.get("y")
    if (
        side not in ("a", "b")
        or not isinstance(x, (int, float))
        or not isinstance(y, (int, float))
        or not math.isfinite(x)
        or not math.isfinite(y)
        or not 0 <= x < game["width"]
        or not 0 <= y < game["height"]
    ):
        game["feedback"] = ("error", "그림 안의 유효한 좌표를 선택해 주세요.")
        return

    boxes = tuple(DifferenceBox(*values) for values in game["boxes"])
    warp_matrix = np.asarray(game["warp_matrix"], dtype=np.float32)
    reference_x, reference_y = map_point_to_reference(x, y, side, warp_matrix)
    box_index = find_clicked_box(
        reference_x,
        reference_y,
        boxes,
        tolerance=CLICK_TOLERANCE_PX,
    )
    if box_index is None:
        game["feedback"] = ("error", "이곳에는 차이가 없어요. 다시 찾아보세요.")
        return
    if box_index in game["found"]:
        game["feedback"] = ("info", "이미 찾은 차이예요.")
        return

    game["found"].append(box_index)
    game["feedback"] = ("success", "정답입니다! 차이를 하나 찾았습니다.")
    if len(game["found"]) == len(boxes):
        game["deadline"] = None
        game["finished"] = True


def _handle_component_click() -> None:
    game = st.session_state[GAME_STATE_KEY]
    component_state = st.session_state[COMPONENT_KEY]
    _process_click(game, getattr(component_state, "click", None))


def _show_feedback(feedback: tuple[str, str] | None) -> None:
    if feedback is None:
        return
    level, message = feedback
    {
        "error": st.error,
        "info": st.info,
        "success": st.success,
        "warning": st.warning,
    }[level](message)


def render_difference_game() -> None:
    pairs = sorted(
        path.stem.removesuffix("_a")
        for path in SAMPLE_DIFF_DIR.glob("*_a.png")
    )
    if not pairs:
        st.error("그림 예제를 찾지 못했습니다. sample_images/diff 폴더를 확인해 주세요.")
        return

    selected_pair = st.selectbox("그림 쌍 선택", pairs, key="difference_game_pair")
    image_a = cv2.imread(str(SAMPLE_DIFF_DIR / f"{selected_pair}_a.png"))
    image_b = cv2.imread(str(SAMPLE_DIFF_DIR / f"{selected_pair}_b.png"))
    if image_a is None or image_b is None:
        st.error("선택한 그림 쌍을 읽지 못했습니다. 예제 파일을 확인해 주세요.")
        return

    try:
        detection = detect_differences(image_a, image_b)
    except ValueError as error:
        st.error(str(error))
        return
    if not detection.boxes:
        st.error("차이 영역을 찾지 못했습니다. 다른 그림 쌍을 선택해 주세요.")
        return

    game = st.session_state.get(GAME_STATE_KEY)
    if game is None or game["pair"] != selected_pair:
        game = _new_game_state(selected_pair)
        st.session_state[GAME_STATE_KEY] = game
    height, width = image_a.shape[:2]
    game["boxes"] = [
        (box.x, box.y, box.width, box.height) for box in detection.boxes
    ]
    game["warp_matrix"] = detection.warp_matrix.tolist()
    game["width"] = width
    game["height"] = height

    st.write("30초 안에 그림 A 또는 그림 B에서 차이가 있는 곳을 클릭하세요.")
    st.button(
        "다시 시작" if game["deadline"] is not None or game["finished"] else "게임 시작",
        key="start_difference_game",
        on_click=_start_game,
        icon=":material/play_arrow:",
    )

    remaining = (
        game["deadline"] is not None
        and not game["finished"]
        and game["deadline"] > time.time()
    )

    @st.fragment(run_every="1s" if remaining else None)
    def show_timer() -> None:
        current_game = st.session_state[GAME_STATE_KEY]
        deadline = current_game["deadline"]
        if deadline is None:
            label = "완료" if current_game["finished"] else "30초"
            st.metric("남은 시간", label)
            return

        seconds_left = max(0, math.ceil(deadline - time.time()))
        if seconds_left == 0:
            current_game["deadline"] = None
            current_game["finished"] = True
            current_game["feedback"] = (
                "warning",
                "시간이 끝났습니다. 정답을 표시합니다.",
            )
            st.rerun()
        st.metric("남은 시간", f"{seconds_left}초")

    show_timer()
    st.metric("남은 차이", len(detection.boxes) - len(game["found"]))

    with st.expander("키보드로 좌표 입력", expanded=False):
        st.caption(
            f"그림 크기: {width}×{height}px. 좌표를 선택한 뒤 판정 버튼을 누르세요."
        )
        with st.form("difference_game_coordinates"):
            side = st.selectbox(
                "그림 위치",
                ["a", "b"],
                format_func=lambda value: f"그림 {value.upper()}",
                key="difference_game_coordinate_side",
            )
            x_coordinate = st.number_input(
                "가로 좌표",
                min_value=0,
                max_value=width - 1,
                step=1,
                key="difference_game_coordinate_x",
            )
            y_coordinate = st.number_input(
                "세로 좌표",
                min_value=0,
                max_value=height - 1,
                step=1,
                key="difference_game_coordinate_y",
            )
            submitted = st.form_submit_button("좌표 판정")
        if submitted:
            _process_click(
                game,
                {"side": side, "x": x_coordinate, "y": y_coordinate},
            )

    feedback = game["feedback"]
    if game["finished"] and len(game["found"]) == len(detection.boxes):
        st.success("모든 차이를 찾았습니다!")
    else:
        _show_feedback(feedback)

    boxes_a = [
        {"x": box.x, "y": box.y, "width": box.width, "height": box.height}
        for box in detection.boxes
    ]
    boxes_b = [
        vars(map_reference_box(box, "b", detection.warp_matrix))
        for box in detection.boxes
    ]
    _GAME_BOARD(
        key=COMPONENT_KEY,
        data=json.dumps(
            {
            "image_a": _encode_preview(image_a),
            "image_b": _encode_preview(image_b),
            "width": width,
            "height": height,
            "boxes_a": boxes_a,
            "boxes_b": boxes_b,
            "found": game["found"],
            "reveal": game["finished"],
            "active": remaining,
            "deadline_ms": int(game["deadline"] * 1000)
            if game["deadline"] is not None
            else 0,
            },
            ensure_ascii=False,
        ),
        on_click_change=_handle_component_click,
    )
