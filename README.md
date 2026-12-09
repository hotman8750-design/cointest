# 한국 동전 합계

OpenCV의 전통 영상 처리로 사진 속 10원·50원·100원·500원 동전 후보를 찾고 개수와 합계를 표시하는 Streamlit 앱입니다. 딥러닝과 외부 비전 API는 사용하지 않습니다.

## 로컬 실행

Python 3.12 환경에서 프로젝트 가상환경을 만든 뒤 실행합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\streamlit.exe run app.py
```

테스트 실행:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 틀린 그림 찾기

앱 상단에서 **틀린 그림 찾기**를 선택하고 `diff_01` 또는 `diff_02`를 고른 뒤 **게임 시작**을 누릅니다. 30초 안에 그림 A나 B에서 차이가 있는 부분을 클릭하세요. 검출 영역에서 10픽셀 이내의 클릭도 정답으로 인정하며, 시간이 끝나면 남은 차이를 그림에 표시합니다. 마우스 대신 펼침 영역의 좌표 입력으로 판정할 수도 있습니다.

## Streamlit Community Cloud 게시

1. Streamlit Community Cloud에서 **Create app**을 선택합니다.
2. 저장소 `hotman8750-design/cointest`, 브랜치 `main`, 앱 파일 `app.py`를 선택합니다.
3. 배포가 끝나면 Cloud가 `requirements.txt`에서 앱 의존성을 설치합니다.

## 사진과 개인정보

- 예제 사진은 저장소의 합성 이미지입니다.
- 로컬 실행에서는 업로드·카메라 사진이 이 앱을 실행하는 PC에서 메모리로 처리됩니다.
- Community Cloud에서는 처리를 위해 업로드·카메라 사진이 Streamlit 앱 서버로 전송되어 메모리에서 처리됩니다. Cloud 사용자는 이 전송을 이해하고 동의한 뒤 사진을 입력해야 합니다.
- 사진을 파일·데이터베이스·로그에 저장하지 않으며 외부 비전 API로 보내지 않습니다.
- `.venv`, 캐시, 비밀값 파일은 저장소에 올리지 않습니다.

## 한계

검출은 후보 원, 색상, 상대 크기 규칙을 사용합니다. 예제 사진 6개의 정답은 테스트하지만, 조명·배경·촬영 각도가 크게 달라지는 실제 사진에서는 결과가 틀리거나 동전을 놓칠 수 있습니다. 결과 이미지를 확인하고 실제 사진으로 별도 검증하세요.

## 예제 데이터 출처

`sample_images/DATA_SOURCE.md`에 설명된 코드 생성 합성 이미지이며, 실제 화폐 사진은 포함하지 않습니다.
