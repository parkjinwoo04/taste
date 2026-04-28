from __future__ import annotations

import os
from dataclasses import asdict

import pandas as pd
import pydeck as pdk
import streamlit as st
from dotenv import load_dotenv

from modules.processing.text_ko import DEFAULT_KEYWORDS, Review, keyword_matches
from modules.providers.kakao_local import KakaoLocalClient
from modules.scoring.scorer import score_restaurant


load_dotenv()


def _get_kakao_key() -> str:
    return (os.getenv("KAKAO_REST_API_KEY") or "").strip()


@st.cache_data(show_spinner=False, ttl=60 * 10)
def geocode_location(kakao_key: str, location_query: str) -> tuple[float, float] | None:
    client = KakaoLocalClient(kakao_key)
    docs, _ = client.address_search(location_query)
    if not docs:
        return None
    addr = docs[0].get("address") or {}
    # Kakao returns x=lng, y=lat as strings
    x = addr.get("x") or docs[0].get("x")
    y = addr.get("y") or docs[0].get("y")
    if not x or not y:
        return None
    return float(x), float(y)


@st.cache_data(show_spinner=False, ttl=60 * 10)
def search_restaurants(
    kakao_key: str,
    query: str,
    *,
    x: float | None,
    y: float | None,
    radius_m: int,
    size: int,
) -> pd.DataFrame:
    client = KakaoLocalClient(kakao_key)
    places, meta = client.keyword_search(
        query,
        x=x,
        y=y,
        radius_m=radius_m,
        category_group_code="FD6",
        size=size,
        page=1,
    )

    rows = []
    for p in places:
        rows.append(
            {
                "place_id": p.id,
                "name": p.name,
                "category": p.category,
                "address": p.address,
                "road_address": p.road_address,
                "phone": p.phone,
                "place_url": p.place_url,
                "lng": p.x,
                "lat": p.y,
                "distance_m": p.distance_m,
                "meta_is_end": bool(meta.get("is_end", False)),
            }
        )
    return pd.DataFrame(rows)


def _parse_uploaded_reviews(df: pd.DataFrame) -> dict[str, list[Review]]:
    """
    Expect columns:
    - place_id (optional) OR name (required if no place_id)
    - review_text (required)
    - rating (optional, 1~5)
    """
    df = df.copy()
    cols = {c.lower(): c for c in df.columns}
    text_col = cols.get("review_text") or cols.get("text") or cols.get("review")
    if text_col is None:
        raise ValueError("CSV must contain `review_text` column (or `text` / `review`).")

    key_col = cols.get("place_id") or cols.get("id") or cols.get("name")
    if key_col is None:
        raise ValueError("CSV must contain `place_id` (preferred) or `name` column.")

    rating_col = cols.get("rating") or cols.get("stars")

    out: dict[str, list[Review]] = {}
    for _, row in df.iterrows():
        key = str(row.get(key_col, "")).strip()
        if not key:
            continue
        txt = str(row.get(text_col, "")).strip()
        if not txt:
            continue
        rating = None
        if rating_col is not None and row.get(rating_col) is not None and str(row.get(rating_col)).strip() != "":
            try:
                rating = float(row.get(rating_col))
            except Exception:
                rating = None
        out.setdefault(key, []).append(Review(text=txt, rating=rating))
    return out


def _map_view(df: pd.DataFrame) -> None:
    if df.empty:
        return
    if not {"lat", "lng"}.issubset(df.columns):
        return

    center_lat = float(df["lat"].astype(float).mean())
    center_lng = float(df["lng"].astype(float).mean())

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=df,
        get_position=["lng", "lat"],
        get_radius=70,
        radius_min_pixels=3,
        radius_max_pixels=12,
        get_fill_color=[255, 99, 71, 160],
        pickable=True,
    )

    tooltip = {
        "html": "<b>{name}</b><br/>{category}<br/>{road_address}",
        "style": {"backgroundColor": "rgba(0,0,0,0.7)", "color": "white"},
    }

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lng, zoom=13, pitch=0),
        tooltip=tooltip,
        map_style="mapbox://styles/mapbox/light-v9",
    )

    st.pydeck_chart(deck, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="맛집 추천", layout="wide")
    st.title("맛집 추천 (Kakao Local + 리뷰 분석)")

    kakao_key = _get_kakao_key()
    if not kakao_key:
        st.warning("환경변수 `KAKAO_REST_API_KEY`가 필요합니다. `README.md`를 참고해 `.env`를 설정하세요.")
        st.stop()

    with st.sidebar:
        st.header("검색 설정")
        location_query = st.text_input("지역(주소/키워드)", value="강남역")
        radius_m = st.slider("반경 (m)", 500, 5000, 1500, step=100)
        size = st.slider("결과 개수", 5, 15, 12)

        st.divider()
        st.header("키워드 필터")
        keyword = st.text_input("키워드 (예: 혼밥/주차장/데이트)", value="혼밥")
        use_preset_keywords = st.checkbox("프리셋 키워드 사전 사용", value=True)

        st.divider()
        st.header("리뷰 데이터 (선택)")
        st.caption("Kakao Local은 리뷰 본문 제공이 제한적일 수 있어, 리뷰 텍스트는 CSV 업로드로 결합합니다.")
        uploaded = st.file_uploader("리뷰 CSV 업로드", type=["csv"])
        st.caption("CSV 컬럼 예시: place_id,name,review_text,rating")

    # Geocode
    loc = geocode_location(kakao_key, location_query) if location_query else None
    if location_query and not loc:
        st.error("위치 검색에 실패했습니다. 더 구체적인 주소/지역명을 입력해 주세요.")
        st.stop()

    x = loc[0] if loc else None
    y = loc[1] if loc else None

    # Search query: include keyword in query to improve relevance.
    query = f"{location_query} 맛집"
    st.subheader("1) 음식점 검색")
    st.caption(f"검색어: `{query}` (반경 {radius_m}m)")

    df_places = search_restaurants(kakao_key, query, x=x, y=y, radius_m=radius_m, size=size)
    if df_places.empty:
        st.info("검색 결과가 없습니다. 반경을 늘리거나 지역명을 바꿔보세요.")
        st.stop()

    colA, colB = st.columns([1.15, 0.85], gap="large")
    with colB:
        st.subheader("지도")
        _map_view(df_places)

    # Reviews (optional)
    reviews_by_key: dict[str, list[Review]] = {}
    if uploaded is not None:
        try:
            df_reviews = pd.read_csv(uploaded)
            reviews_by_key = _parse_uploaded_reviews(df_reviews)
        except Exception as e:
            st.error(f"리뷰 CSV 파싱 실패: {e}")
            reviews_by_key = {}

    # Compute scores
    rows = []
    for _, r in df_places.iterrows():
        place_id = str(r.get("place_id", "")).strip()
        name = str(r.get("name", "")).strip()
        key = place_id if place_id and place_id in reviews_by_key else name
        reviews = reviews_by_key.get(key, [])

        # If no uploaded reviews, use a tiny placeholder set so the app still works.
        if not reviews:
            reviews = [
                Review(text="맛있고 친절해요", rating=5.0),
                Review(text="분위기 좋아요", rating=4.0),
                Review(text="가격은 조금 있어요", rating=3.0),
            ]

        rs = score_restaurant(reviews=reviews, fallback_avg_rating=None)

        # Keyword relevance from reviews
        kw_dict = DEFAULT_KEYWORDS if use_preset_keywords else {keyword: [keyword]}
        kw_counts = {}
        for rv in reviews:
            m = keyword_matches(rv.text, kw_dict)
            for k, c in m.items():
                kw_counts[k] = kw_counts.get(k, 0) + c

        top_kws = sorted(kw_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        top_kw_str = ", ".join([k for k, _ in top_kws]) if top_kws else ""

        rows.append(
            {
                "place_id": place_id,
                "name": name,
                "category": r.get("category", ""),
                "road_address": r.get("road_address", ""),
                "distance_m": r.get("distance_m", None),
                "score": rs.score,
                "trust": rs.trust,
                "weighted_rating": rs.weighted_rating,
                "sentiment": rs.sentiment,
                "review_quality": rs.review_quality,
                "signals": asdict(rs.signals),
                "top_keywords": top_kw_str,
                "place_url": r.get("place_url", ""),
                "lat": r.get("lat"),
                "lng": r.get("lng"),
                "sample_reviews": [rv.text for rv in reviews[:3]],
            }
        )

    df_rank = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

    # Keyword filtering
    if keyword.strip():
        needle = keyword.strip()
        df_rank["_kw_hit"] = df_rank["top_keywords"].fillna("").str.contains(needle, case=False, regex=False)
        df_rank = df_rank.sort_values(["_kw_hit", "score"], ascending=[False, False]).drop(columns=["_kw_hit"])

    with colA:
        st.subheader("2) 추천 결과")
        st.caption("점수는 (평점 + 감성 + 리뷰품질) 기반이며, 광고 의심/저평점 과다 패턴을 페널티로 반영합니다.")

        for i, row in df_rank.iterrows():
            with st.container(border=True):
                st.markdown(f"**#{i+1} {row['name']}**")
                st.write(row.get("category", ""))
                st.write(row.get("road_address", ""))

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("맛집 점수", f"{row['score']}")
                c2.metric("신뢰도", f"{row['trust']}")
                c3.metric("가중 평점", f"{row['weighted_rating']}")
                c4.metric("감성", f"{row['sentiment']}")

                if row.get("top_keywords"):
                    st.write(f"**Top 키워드**: {row['top_keywords']}")

                sig = row.get("signals", {}) or {}
                with st.expander("의심/품질 신호 보기"):
                    st.json(sig)
                    st.write("**샘플 리뷰**")
                    for t in (row.get("sample_reviews") or [])[:3]:
                        st.write(f"- {t}")

                if row.get("place_url"):
                    st.link_button("Kakao Place 열기", str(row["place_url"]))


if __name__ == "__main__":
    main()

