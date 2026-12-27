from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import chromadb
import folium
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pyproj import Geod
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "pois_shinjuku.csv"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "spatial_rag_pois"

ANCHOR_NAME = "新宿駅"
ANCHOR_LAT = 35.6896
ANCHOR_LON = 139.7005
GEOD = Geod(ellps="WGS84")

MIN_RADIUS_M = 100
MAX_RADIUS_M = 3000

CATEGORY_ENUM_TO_JP: dict[str, str] = {
    "cafe": "カフェ",
    "restaurant": "レストラン",
    "bar": "バー",
    "bakery": "ベーカリー",
    "bookstore": "書店",
    "park": "公園",
    "convenience_store": "コンビニ",
}

CATEGORY_ALIASES: dict[str, str] = {
    "cafe": "cafe",
    "coffee": "cafe",
    "coffee_shop": "cafe",
    "カフェ": "cafe",
    "喫茶": "cafe",
    "喫茶店": "cafe",
    "コーヒー": "cafe",
    "珈琲": "cafe",
    "restaurant": "restaurant",
    "レストラン": "restaurant",
    "食堂": "restaurant",
    "ダイニング": "restaurant",
    "bar": "bar",
    "バー": "bar",
    "居酒屋": "bar",
    "bakery": "bakery",
    "ベーカリー": "bakery",
    "パン屋": "bakery",
    "パン": "bakery",
    "bookstore": "bookstore",
    "book_store": "bookstore",
    "bookshop": "bookstore",
    "書店": "bookstore",
    "本屋": "bookstore",
    "park": "park",
    "公園": "park",
    "convenience_store": "convenience_store",
    "convenience": "convenience_store",
    "コンビニ": "convenience_store",
    "コンビニエンスストア": "convenience_store",
}

SEMANTIC_ATTRIBUTE_EXAMPLES: tuple[str, ...] = (
    "静か",
    "落ち着ける",
    "集中できる",
    "勉強",
    "電源",
    "Wi-Fi",
    "席が広い",
    "コーヒーが美味しい",
    "テラス席",
    "丁寧な接客",
)

HF_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_EMBED_MODEL = "text-embedding-3-small"


def clamp_radius_m(radius_m: int) -> int:
    """検索半径を許容範囲 [MIN_RADIUS_M, MAX_RADIUS_M] に丸める。"""
    return max(MIN_RADIUS_M, min(MAX_RADIUS_M, int(radius_m)))


def normalize_category(raw_category: Any) -> str | None:
    """カテゴリ文字列を内部列挙値へ正規化する（未指定・不明時は None）。"""
    if not isinstance(raw_category, str):
        return None
    key = raw_category.strip().lower()
    if not key:
        return None
    return CATEGORY_ALIASES.get(key)


def reset_search_state(default_radius_m: int) -> None:
    """検索結果関連の session_state を初期化する。"""
    st.session_state.search_clicked = False
    st.session_state.last_result_df = None
    st.session_state.last_intent = None
    st.session_state.last_effective_radius_m = default_radius_m
    st.session_state.last_is_mock = True
    st.session_state.last_query = ""


def _extract_json_text(content: str) -> dict[str, Any]:
    """LLM 応答から JSON 部分を安全に抽出する。"""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start : end + 1])
        raise


def parse_intent(user_query: str, slider_radius_m: int, api_key: str | None) -> tuple[dict[str, Any], bool]:
    """
    ユーザー入力から意図を抽出する。
    出力スキーマ: {anchor, radius_m, category, semantic_attributes}
    - API Key がない場合は Mock を使用
    - 失敗時も Mock にフォールバック
    """
    safe_slider_radius_m = clamp_radius_m(slider_radius_m)
    mock_intent: dict[str, Any] = {
        "anchor": ANCHOR_NAME,
        "radius_m": safe_slider_radius_m,
        "category": None,
        "semantic_attributes": ["静か"],
    }
    if not api_key:
        return mock_intent, True

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        category_spec = ", ".join(
            f'"{enum_key}" ({jp_label})' for enum_key, jp_label in CATEGORY_ENUM_TO_JP.items()
        )
        attr_examples = ", ".join(f'"{attr}"' for attr in SEMANTIC_ATTRIBUTE_EXAMPLES)
        prompt = (
            "次の検索文を JSON で解析してください。\n"
            "必ず以下のスキーマの JSON オブジェクトのみを返してください：\n"
            '{"anchor": "地名または駅名", "radius_m": 整数(メートル) または null, '
            '"category": 列挙値 または null, "semantic_attributes": ["属性1", "属性2"]}\n\n'
            f"- anchor: 基準となる駅名・場所（未指定なら \"{ANCHOR_NAME}\"）\n"
            f"- radius_m: 距離しきい値をメートル整数で抽出（{MIN_RADIUS_M}〜{MAX_RADIUS_M}）。"
            "徒歩N分は約 N*80m で換算。未指定なら null\n"
            f"- category: 次の列挙値のいずれか、または該当なし/未指定なら null: {category_spec}\n"
            f"- semantic_attributes: 必ず文字列の配列（JSON array）で返す。"
            f"雰囲気・設備・評価などの短いキーワードに分割すること。例: [{attr_examples}]\n\n"
            f"検索文: {user_query}"
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": "あなたは地理検索用の情報抽出器です。指定スキーマの JSON オブジェクトのみ返してください。",
                },
                {"role": "user", "content": prompt},
            ],
        )
        content = resp.choices[0].message.content or ""
        parsed = _extract_json_text(content)

        raw_anchor = parsed.get("anchor")
        anchor = str(raw_anchor).strip() if raw_anchor else ANCHOR_NAME

        raw_radius = parsed.get("radius_m")
        if (
            isinstance(raw_radius, (int, float))
            and not isinstance(raw_radius, bool)
            and math.isfinite(raw_radius)
        ):
            radius_m = clamp_radius_m(int(round(raw_radius)))
        else:
            radius_m = safe_slider_radius_m

        category = normalize_category(parsed.get("category"))

        raw_attrs = parsed.get("semantic_attributes")
        if isinstance(raw_attrs, list):
            semantic_attributes = [str(a).strip() for a in raw_attrs if str(a).strip()]
        elif isinstance(raw_attrs, str) and raw_attrs.strip():
            semantic_attributes = [raw_attrs.strip()]
        else:
            semantic_attributes = []
        if not semantic_attributes:
            semantic_attributes = ["静か"]

        normalized: dict[str, Any] = {
            "anchor": anchor,
            "radius_m": radius_m,
            "category": category,
            "semantic_attributes": semantic_attributes,
        }
        return normalized, False
    except Exception:
        return mock_intent, True


@st.cache_data
def load_poi_data(csv_path: Path) -> pd.DataFrame:
    """CSV を読み込み、GeoPandas で扱える形にする。"""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV ファイルが見つかりません: {csv_path}")
    df = pd.read_csv(csv_path, encoding="utf-8")
    required_cols = {"id", "name", "category", "lat", "lon", "reviews"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV の必須列が不足しています: {missing}")
    return df


def spatial_filter(
    df: pd.DataFrame,
    distance_m: int,
    category: str | None = None,
) -> pd.DataFrame:
    """
    新宿駅からの測地距離（WGS84 楕円体）を算出し、distance_m 以内・指定カテゴリの POI のみ返す。
    """
    if df.empty:
        out = df.copy()
        out["distance_m"] = pd.Series(dtype=float)
        return out

    filtered = df.copy()
    lons = filtered["lon"].astype(float).to_numpy()
    lats = filtered["lat"].astype(float).to_numpy()
    anchor_lons = np.full(len(filtered), ANCHOR_LON, dtype=float)
    anchor_lats = np.full(len(filtered), ANCHOR_LAT, dtype=float)
    _, _, distances_m = GEOD.inv(anchor_lons, anchor_lats, lons, lats)
    filtered["distance_m"] = distances_m

    filtered = filtered[filtered["distance_m"] <= distance_m].copy()

    if category is not None:
        normalized = normalize_category(category)
        if normalized is not None:
            jp_category = CATEGORY_ENUM_TO_JP[normalized]
            filtered = filtered[filtered["category"] == jp_category].copy()
        else:
            filtered = filtered[filtered["category"] == category].copy()

    filtered = filtered.sort_values("distance_m", ascending=True)
    return filtered.reset_index(drop=True)


@st.cache_resource
def get_chroma_collection():
    """ローカル ChromaDB のコレクションを取得する。"""
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(f"ChromaDB ディレクトリが見つかりません: {CHROMA_DIR}")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(name=COLLECTION_NAME)


@st.cache_resource
def get_hf_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(HF_MODEL_NAME)


def embed_attributes(attributes: list[str], target_dim: int, api_key: str | None) -> np.ndarray | None:
    """
    複数の意味属性をまとめてベクトル化し、(n_attrs, target_dim) の配列で返す。
    - target_dim=1536 かつ API Key がある場合は OpenAI
    - それ以外は HF
    - 次元が合わない場合は None（テキスト一致フォールバック）
    """
    if not attributes:
        return None
    try:
        if target_dim == 1536 and api_key:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            resp = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=attributes)
            mat = np.array([item.embedding for item in resp.data], dtype=np.float32)
        else:
            model = get_hf_model()
            mat = np.array(model.encode(attributes), dtype=np.float32)
        if mat.ndim != 2 or mat.shape != (len(attributes), target_dim):
            return None
        return mat
    except Exception:
        return None


def semantic_top_k(
    filtered_df: pd.DataFrame,
    semantic_attributes: list[str],
    api_key: str | None,
    top_k: int = 3,
) -> pd.DataFrame:
    """
    空間・カテゴリフィルタ後の候補に対して、属性ごとのベクトル類似度の平均で上位を返す。
    ベクトル化不可時は属性ごとの部分一致割合でフォールバックする。
    """
    if filtered_df.empty:
        return filtered_df

    attrs = [str(a).strip() for a in semantic_attributes if str(a).strip()]
    if not attrs:
        attrs = ["静か"]

    collection = get_chroma_collection()
    candidate_ids = [str(int(i)) for i in filtered_df["id"].tolist()]
    raw = collection.get(
        ids=candidate_ids,
        include=["embeddings", "documents", "metadatas"],
    )

    got_ids = raw.get("ids")
    if got_ids is None:
        got_ids = []
    elif isinstance(got_ids, np.ndarray):
        got_ids = got_ids.tolist()
    else:
        got_ids = list(got_ids)

    got_docs = raw.get("documents")
    if got_docs is None:
        got_docs = []
    elif isinstance(got_docs, np.ndarray):
        got_docs = got_docs.tolist()
    else:
        got_docs = list(got_docs)

    got_embs = raw.get("embeddings")
    if got_embs is None:
        got_embs = []
    elif isinstance(got_embs, np.ndarray):
        got_embs = got_embs.tolist()
    else:
        got_embs = list(got_embs)

    if len(got_ids) == 0 or len(got_embs) == 0:
        return filtered_df.head(top_k).copy()

    embs_np = np.array(got_embs, dtype=np.float32)
    if embs_np.ndim != 2 or embs_np.shape[0] == 0:
        return filtered_df.head(top_k).copy()
    target_dim = int(embs_np.shape[1])
    attr_vecs_np = embed_attributes(attributes=attrs, target_dim=target_dim, api_key=api_key)

    rank_df = pd.DataFrame(
        {
            "id": [int(i) for i in got_ids],
            "matched_review": got_docs,
        }
    )
    if attr_vecs_np is not None:
        # 属性ごとのコサイン類似度を算出し、平均スコアで順位付け
        doc_norms = np.linalg.norm(embs_np, axis=1, keepdims=True) + 1e-12
        attr_norms = np.linalg.norm(attr_vecs_np, axis=1, keepdims=True) + 1e-12
        sims_matrix = (embs_np / doc_norms) @ (attr_vecs_np / attr_norms).T
        rank_df["score"] = sims_matrix.mean(axis=1)
    else:
        # フォールバック: 属性ごとに部分一致をチェックして一致率をスコアとする
        reviews = rank_df["matched_review"].astype(str)
        match_counts = np.zeros(len(rank_df), dtype=float)
        for attr in attrs:
            match_counts += reviews.str.contains(attr, case=False, regex=False, na=False).to_numpy(dtype=float)
        rank_df["score"] = match_counts / len(attrs)

    merged = filtered_df.merge(rank_df, on="id", how="inner")
    merged = merged.sort_values(["score", "distance_m"], ascending=[False, True]).head(top_k)
    return merged.copy()


def render_map(result_df: pd.DataFrame, distance_m: int) -> None:
    """Folium 地図を描画する。"""
    m = folium.Map(location=[ANCHOR_LAT, ANCHOR_LON], zoom_start=15, tiles="CartoDB positron")

    # 新宿駅（青）
    folium.Marker(
        location=[ANCHOR_LAT, ANCHOR_LON],
        popup=ANCHOR_NAME,
        icon=folium.Icon(color="blue", icon="info-sign"),
    ).add_to(m)

    # 検索半径バッファ
    folium.Circle(
        radius=distance_m,
        location=[ANCHOR_LAT, ANCHOR_LON],
        color="#3388ff",
        fill=True,
        fill_opacity=0.15,
        weight=2,
        popup=f"距離しきい値: {distance_m}m",
    ).add_to(m)

    # 結果（赤）
    for row in result_df.itertuples(index=False):
        folium.CircleMarker(
            location=[float(row.lat), float(row.lon)],
            radius=7,
            color="red",
            fill=True,
            fill_opacity=0.9,
            popup=f"{row.name} / 約{int(round(row.distance_m))}m",
        ).add_to(m)

    st_folium(m, width=900, height=520, returned_objects=[])


def render_cards(result_df: pd.DataFrame) -> None:
    """検索結果をカード風に表示する。"""
    if result_df.empty:
        st.warning("条件に一致する候補が見つかりませんでした。距離を広げて再検索してください。")
        return

    st.subheader("検索結果 Top-3")
    for idx, row in enumerate(result_df.itertuples(index=False), start=1):
        with st.container(border=True):
            st.markdown(f"**{idx}. {row.name}**")
            st.markdown(f"**距離:** {int(round(row.distance_m))} m")
            st.markdown(f"**レビュー:** {row.matched_review}")


def main() -> None:
    load_dotenv(ROOT / ".env")
    st.set_page_config(page_title="Spatial-RAG MVP", layout="wide")

    # Sidebar
    st.sidebar.header("検索設定")
    distance_slider = st.sidebar.slider("距離の許容範囲 (m)", min_value=100, max_value=1500, value=500, step=50)

    env_api_key = os.getenv("OPENAI_API_KEY", "")
    api_key_input = st.sidebar.text_input(
        "OpenAI APIキー（任意）",
        value="" if env_api_key else "",
        type="password",
        help="未設定でも Mock モードで動作します。",
    )
    api_key = env_api_key or api_key_input or None

    # Main UI
    st.title("Spatial-RAG: 空間・意味ハイブリッド検索プロトタイプ")
    query = st.text_input("検索条件を入力してください（例：新宿駅の近くで、静かなカフェ）")

    # rerun 対策: 検索状態と結果を session_state に保持
    if "search_clicked" not in st.session_state or "last_effective_radius_m" not in st.session_state:
        reset_search_state(distance_slider)

    col_search, col_clear = st.columns([3, 1])
    with col_search:
        search_pressed = st.button("検索", type="primary", use_container_width=True)
    with col_clear:
        clear_pressed = st.button("検索結果をクリア", use_container_width=True)

    if clear_pressed:
        reset_search_state(distance_slider)
        st.info("検索結果をクリアしました。")
        return

    if search_pressed:
        if not query.strip():
            st.warning("検索条件を入力してください。")
            reset_search_state(distance_slider)
            return

        with st.spinner("検索中..."):
            intent, is_mock = parse_intent(query, distance_slider, api_key=api_key)
            raw_radius_m = intent.get("radius_m")
            effective_radius_m = clamp_radius_m(int(raw_radius_m) if raw_radius_m is not None else distance_slider)
            category = intent.get("category")
            semantic_attributes = intent.get("semantic_attributes") or ["静か"]

            poi_df = load_poi_data(CSV_PATH)
            spatial_df = spatial_filter(poi_df, distance_m=effective_radius_m, category=category)
            result_df = semantic_top_k(
                spatial_df,
                semantic_attributes=semantic_attributes,
                api_key=api_key,
                top_k=3,
            )

        st.session_state.search_clicked = True
        st.session_state.last_result_df = result_df
        st.session_state.last_intent = intent
        st.session_state.last_effective_radius_m = effective_radius_m
        st.session_state.last_is_mock = is_mock
        st.session_state.last_query = query

    if not st.session_state.search_clicked or st.session_state.last_result_df is None:
        st.info("検索条件を入力して「検索」を押してください。")
        return

    result_df = st.session_state.last_result_df
    intent = st.session_state.last_intent or {
        "anchor": ANCHOR_NAME,
        "radius_m": distance_slider,
        "category": None,
        "semantic_attributes": ["静か"],
    }
    effective_radius_m = int(st.session_state.last_effective_radius_m)
    is_mock = bool(st.session_state.last_is_mock)
    current_query = st.session_state.last_query

    st.caption(f"直近の検索条件: {current_query}")
    if is_mock:
        st.warning("OpenAI APIキーが未設定、または解析に失敗したため、Mock モードで実行しました。")
    else:
        st.success("意図解析に OpenAI を使用しました。")

    cat_key = intent.get("category")
    cat_display = (
        f"{cat_key} ({CATEGORY_ENUM_TO_JP[cat_key]})"
        if cat_key in CATEGORY_ENUM_TO_JP
        else (cat_key or "指定なし")
    )
    st.caption(
        f"抽出意図: anchor={intent.get('anchor', ANCHOR_NAME)}, "
        f"radius_m={effective_radius_m}m, "
        f"category={cat_display}, "
        f"semantic_attributes={intent.get('semantic_attributes') or ['静か']}"
    )

    render_cards(result_df)
    st.subheader("地図表示")
    render_map(result_df, distance_m=effective_radius_m)


if __name__ == "__main__":
    main()
