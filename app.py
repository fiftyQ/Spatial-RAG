from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import chromadb
import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from shapely.geometry import Point
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "pois_shinjuku.csv"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "spatial_rag_pois"

ANCHOR_NAME = "新宿駅"
ANCHOR_LAT = 35.6896
ANCHOR_LON = 139.7005

HF_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_EMBED_MODEL = "text-embedding-3-small"


def reset_search_state(default_distance: int) -> None:
    """検索結果関連の session_state を初期化する。"""
    st.session_state.search_clicked = False
    st.session_state.last_result_df = None
    st.session_state.last_intent = None
    st.session_state.last_effective_distance = default_distance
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


def parse_intent(user_query: str, slider_distance: int, api_key: str | None) -> tuple[dict[str, Any], bool]:
    """
    ユーザー入力から意図を抽出する。
    - API Key がない場合は Mock を使用
    - 失敗時も Mock にフォールバック
    """
    mock_intent = {"anchor": ANCHOR_NAME, "distance": slider_distance, "keyword": "静か"}
    if not api_key:
        return mock_intent, True

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        prompt = (
            "次の検索文を JSON で解析してください。"
            '必ず {"anchor":"...","distance":数値 or null,"keyword":"..."} 形式だけを返してください。'
            f"\n検索文: {user_query}"
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.0,
            messages=[
                {"role": "system", "content": "あなたは地理検索用の情報抽出器です。JSON のみ返してください。"},
                {"role": "user", "content": prompt},
            ],
        )
        content = resp.choices[0].message.content or ""
        parsed = _extract_json_text(content)
        distance = parsed.get("distance")
        parsed["distance"] = int(distance) if isinstance(distance, (int, float)) else slider_distance
        if not parsed.get("keyword"):
            parsed["keyword"] = "静か"
        if not parsed.get("anchor"):
            parsed["anchor"] = ANCHOR_NAME
        return parsed, False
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


def spatial_filter(df: pd.DataFrame, distance_m: int) -> pd.DataFrame:
    """
    新宿駅からの直線距離を算出し、distance_m 以内の POI のみ返す。
    距離計算はメートル系の座標（EPSG:3857）で実行する。
    """
    gdf = gpd.GeoDataFrame(
        df.copy(),
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )
    gdf_m = gdf.to_crs(epsg=3857)
    anchor_gdf = gpd.GeoDataFrame(
        [{"name": ANCHOR_NAME}],
        geometry=[Point(ANCHOR_LON, ANCHOR_LAT)],
        crs="EPSG:4326",
    ).to_crs(epsg=3857)
    anchor_point = anchor_gdf.geometry.iloc[0]
    gdf_m["distance_m"] = gdf_m.geometry.distance(anchor_point)
    filtered = gdf_m[gdf_m["distance_m"] <= distance_m].copy()
    filtered = filtered.sort_values("distance_m", ascending=True)
    # 描画用に WGS84 へ戻す
    filtered = filtered.to_crs(epsg=4326)
    return pd.DataFrame(filtered.drop(columns=["geometry"]))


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


def embed_keyword(keyword: str, target_dim: int, api_key: str | None) -> np.ndarray | None:
    """
    キーワードをベクトル化する。
    - target_dim=1536 かつ API Key がある場合は OpenAI
    - それ以外は HF
    - 次元が合わない場合は None（テキスト一致フォールバック）
    """
    try:
        if target_dim == 1536 and api_key:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            resp = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=keyword)
            vec = np.array(resp.data[0].embedding, dtype=np.float32)
        else:
            model = get_hf_model()
            vec = np.array(model.encode(keyword), dtype=np.float32)
        if vec.shape[0] != target_dim:
            return None
        return vec
    except Exception:
        return None


def semantic_top_k(
    filtered_df: pd.DataFrame,
    keyword: str,
    api_key: str | None,
    top_k: int = 3,
) -> pd.DataFrame:
    """
    空間フィルタ後の候補に対して、ベクトル類似度で上位を返す。
    ベクトル化不可時はレビュー内キーワード一致でフォールバックする。
    """
    if filtered_df.empty:
        return filtered_df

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
    query_vec = embed_keyword(keyword=keyword, target_dim=target_dim, api_key=api_key)

    rank_df = pd.DataFrame(
        {
            "id": [int(i) for i in got_ids],
            "matched_review": got_docs,
        }
    )
    if query_vec is not None:
        # コサイン類似度
        doc_norm = np.linalg.norm(embs_np, axis=1) + 1e-12
        q_norm = np.linalg.norm(query_vec) + 1e-12
        sims = (embs_np @ query_vec) / (doc_norm * q_norm)
        rank_df["score"] = sims
    else:
        # フォールバック: キーワード文字列一致（Mock 安全策）
        rank_df["score"] = rank_df["matched_review"].astype(str).str.contains(keyword, na=False).astype(float)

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
    if "search_clicked" not in st.session_state:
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
            effective_distance = int(intent.get("distance", distance_slider))
            keyword = str(intent.get("keyword", "静か"))

            poi_df = load_poi_data(CSV_PATH)
            spatial_df = spatial_filter(poi_df, distance_m=effective_distance)
            result_df = semantic_top_k(spatial_df, keyword=keyword, api_key=api_key, top_k=3)

        st.session_state.search_clicked = True
        st.session_state.last_result_df = result_df
        st.session_state.last_intent = intent
        st.session_state.last_effective_distance = effective_distance
        st.session_state.last_is_mock = is_mock
        st.session_state.last_query = query

    if not st.session_state.search_clicked or st.session_state.last_result_df is None:
        st.info("検索条件を入力して「検索」を押してください。")
        return

    result_df = st.session_state.last_result_df
    intent = st.session_state.last_intent or {"anchor": ANCHOR_NAME, "distance": distance_slider, "keyword": "静か"}
    effective_distance = int(st.session_state.last_effective_distance)
    is_mock = bool(st.session_state.last_is_mock)
    current_query = st.session_state.last_query

    st.caption(f"直近の検索条件: {current_query}")
    if is_mock:
        st.warning("OpenAI APIキーが未設定、または解析に失敗したため、Mock モードで実行しました。")
    else:
        st.success("意図解析に OpenAI を使用しました。")

    st.caption(
        f"抽出意図: anchor={intent.get('anchor', ANCHOR_NAME)}, "
        f"distance={effective_distance}m, keyword={intent.get('keyword', '静か')}"
    )

    render_cards(result_df)
    st.subheader("地図表示")
    render_map(result_df, distance_m=effective_distance)


if __name__ == "__main__":
    main()
