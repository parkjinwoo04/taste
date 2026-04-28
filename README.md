# Streamlit 맛집 추천 앱

Kakao Local API를 사용해 합법적으로 음식점 정보를 가져오고, 리뷰 텍스트(샘플/외부 입력 기반)를 전처리하여 **맛집 점수**를 계산해 추천합니다.

> 참고: Kakao Local API는 Google Places처럼 풍부한 리뷰 본문을 직접 제공하지 않는 경우가 많습니다.  
> 이 프로젝트는 (1) 음식점 목록/평점 수준의 “장소 데이터”는 Kakao Local API로 수집하고, (2) 리뷰 텍스트는 사용자가 붙여넣거나(또는 합법적 소스/내부 데이터) CSV로 업로드해 결합할 수 있는 구조로 만들었습니다.

## 준비물

- Python 3.10+
- Kakao Developers REST API 키(앱 키)

## 설치

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 환경변수 설정

프로젝트 루트에 `.env` 파일을 만들고 아래처럼 설정하세요.

```env
KAKAO_REST_API_KEY=YOUR_KAKAO_REST_API_KEY
```

## 실행

```bash
streamlit run app.py
```

## 폴더 구조

- `app.py`: Streamlit UI
- `modules/providers/kakao_local.py`: Kakao Local API 클라이언트
- `modules/processing/text_ko.py`: 한국어 텍스트 클리닝/스팸 패턴/키워드 추출/간단 감성
- `modules/scoring/scorer.py`: 맛집 점수 계산 + 페널티/신뢰도

