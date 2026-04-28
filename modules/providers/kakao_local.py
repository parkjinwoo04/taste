from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import requests


KAKAO_LOCAL_BASE_URL = "https://dapi.kakao.com"


@dataclass(frozen=True)
class KakaoPlace:
    id: str
    name: str
    category: str
    address: str
    road_address: str
    phone: str
    place_url: str
    x: float  # longitude
    y: float  # latitude
    distance_m: Optional[int] = None


class KakaoLocalClient:
    """
    Minimal Kakao Local client.
    Docs: https://developers.kakao.com/docs/latest/ko/local/dev-guide
    """

    def __init__(self, rest_api_key: str, timeout_s: int = 10) -> None:
        self.rest_api_key = rest_api_key.strip()
        self.timeout_s = timeout_s
        if not self.rest_api_key:
            raise ValueError("Kakao REST API key is required.")

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"KakaoAK {self.rest_api_key}"}

    def keyword_search(
        self,
        query: str,
        *,
        x: Optional[float] = None,
        y: Optional[float] = None,
        radius_m: Optional[int] = None,
        category_group_code: Optional[str] = "FD6",
        size: int = 15,
        page: int = 1,
    ) -> tuple[list[KakaoPlace], dict[str, Any]]:
        """
        Search places by keyword.
        - category_group_code=FD6 filters to restaurants.
        - When x,y,radius are provided, it biases by location.
        """
        params: dict[str, Any] = {
            "query": query,
            "size": max(1, min(size, 15)),
            "page": max(1, min(page, 45)),
        }
        if x is not None and y is not None:
            params["x"] = x
            params["y"] = y
        if radius_m is not None:
            params["radius"] = max(0, min(int(radius_m), 20000))
        if category_group_code:
            params["category_group_code"] = category_group_code

        r = requests.get(
            f"{KAKAO_LOCAL_BASE_URL}/v2/local/search/keyword.json",
            headers=self._headers(),
            params=params,
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        payload = r.json()
        docs = payload.get("documents", []) or []
        meta = payload.get("meta", {}) or {}

        places: list[KakaoPlace] = []
        for d in docs:
            try:
                places.append(
                    KakaoPlace(
                        id=str(d.get("id", "")),
                        name=str(d.get("place_name", "")),
                        category=str(d.get("category_name", "")),
                        address=str(d.get("address_name", "")),
                        road_address=str(d.get("road_address_name", "")),
                        phone=str(d.get("phone", "")),
                        place_url=str(d.get("place_url", "")),
                        x=float(d.get("x")),
                        y=float(d.get("y")),
                        distance_m=int(d["distance"]) if d.get("distance") else None,
                    )
                )
            except Exception:
                # Be resilient to partial API data.
                continue

        return places, meta

    def address_search(self, query: str, *, size: int = 10, page: int = 1) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Convert a user location string into coordinates via address search.
        """
        params: dict[str, Any] = {
            "query": query,
            "size": max(1, min(size, 10)),
            "page": max(1, min(page, 45)),
        }
        r = requests.get(
            f"{KAKAO_LOCAL_BASE_URL}/v2/local/search/address.json",
            headers=self._headers(),
            params=params,
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        payload = r.json()
        docs = payload.get("documents", []) or []
        meta = payload.get("meta", {}) or {}
        return docs, meta

