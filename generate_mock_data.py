"""
Spatial-RAG 第一步：在新宿站周边生成模拟 POI 并写入 CSV。

- 中心：纬度 35.6896、经度 139.7005（新宿站）
- 在半径 1.5 km 圆盘内均匀随机布点 50 个
- 输出：data/pois_shinjuku.csv（UTF-8）
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

# 新宿駅（WGS84）
CENTER_LAT = 35.6896
CENTER_LON = 139.7005
# 分布半径（メートル）— 要件は 1.5 km 以内
MAX_RADIUS_M = 1500
N_POIS = 50
OUTPUT_PATH = Path(__file__).resolve().parent / "data" / "pois_shinjuku.csv"

# カテゴリと店名のプール（モック用）
CATEGORIES = ["カフェ", "レストラン", "バー", "ベーカリー", "書店", "公園", "コンビニ"]

NAME_PREFIXES = [
    "新宿", "西新宿", "南新宿", "代々木", "北参道", "百人町", "大ガード",
]
NAME_SUFFIXES = [
    "珈琲", "茶房", "キッチン", "ダイニング", "バル", "ベーカリー", "文庫", "テラス", "ラウンジ",
]

# 感情・雰囲気がはっきりしたレビュー断片（複数を組み合わせて 1 セルに格納）
REVIEW_FRAGMENTS_QUIET = [
    "とても静かで集中できる。",
    "平日の午後は空いていて落ち着ける。",
    "店内が騒がしくて会話しづらい。",
    "BGM が大きめでにぎやか。",
    "角の席は外の音が気になる。",
]
REVIEW_FRAGMENTS_TASTE = [
    "コーヒーが美味しい。",
    "スイーツの甘さが控えめで好み。",
    "ランチのスープが絶品。",
    "パンが焼きたてで香ばしい。",
]
REVIEW_FRAGMENTS_SPACE = [
    "席間隔が広くて快適。",
    "カウンターだけど居心地がいい。",
    "テラス席から街並みが見える。",
    "店内が狭くて混雑しがち。",
]
REVIEW_FRAGMENTS_SERVICE = [
    "スタッフの対応が丁寧。",
    "注文まで少し待った。",
    "セルフだが分かりやすい。",
]


def random_point_in_disk(center_lat: float, center_lon: float, max_radius_m: float) -> tuple[float, float]:
    """
    中心から max_radius_m 以内に一様（面積基準）でランダムな点を返す。
    小範囲のため、メートル→度への近似で緯度経度オフセットを計算する。
    """
    # r = R * sqrt(u) で円内の一様分布
    r_m = max_radius_m * math.sqrt(random.random())
    theta = random.uniform(0, 2 * math.pi)
    # 北方向 y、東方向 x（メートル）
    dy_m = r_m * math.cos(theta)
    dx_m = r_m * math.sin(theta)
    dlat = dy_m / 111_000.0
    dlon = dx_m / (111_000.0 * math.cos(math.radians(center_lat)))
    return center_lat + dlat, center_lon + dlon


def build_review() -> str:
    """1 件分の reviews テキスト（短文を 2〜4 個結合）"""
    pools = [
        random.choice(REVIEW_FRAGMENTS_QUIET),
        random.choice(REVIEW_FRAGMENTS_TASTE),
        random.choice(REVIEW_FRAGMENTS_SPACE),
    ]
    if random.random() < 0.5:
        pools.append(random.choice(REVIEW_FRAGMENTS_SERVICE))
    random.shuffle(pools)
    return "".join(pools)


def random_poi_name(category: str) -> str:
    base = f"{random.choice(NAME_PREFIXES)}{random.choice(NAME_SUFFIXES)}"
    if category == "公園":
        return f"{random.choice(NAME_PREFIXES)}第{random.randint(1, 3)}公園"
    if category == "コンビニ":
        return f"{base}前店"
    return base


def main() -> None:
    random.seed(42)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str | float]] = []
    for i in range(1, N_POIS + 1):
        lat, lon = random_point_in_disk(CENTER_LAT, CENTER_LON, MAX_RADIUS_M)
        category = random.choice(CATEGORIES)
        rows.append(
            {
                "id": i,
                "name": random_poi_name(category),
                "category": category,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "reviews": build_review(),
            }
        )

    fieldnames = ["id", "name", "category", "lat", "lon", "reviews"]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"生成完了: {OUTPUT_PATH} （{N_POIS} 件、中心: 新宿駅, 半径 ≤ {MAX_RADIUS_M} m）")


if __name__ == "__main__":
    main()
