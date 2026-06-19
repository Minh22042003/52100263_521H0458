import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import faiss
from sentence_transformers import SentenceTransformer
from utils.graph import build_symbol_network
import streamlit.components.v1 as components

# ----------------------
# Page config
# ----------------------
st.set_page_config(
    page_title="Symbol-based Music Analysis",
    layout="wide"
)

st.title("🎵 Symbol-based Music Dashboard")

# ----------------------
# Load dữ liệu thật - VỚI ERROR HANDLING
# ----------------------
@st.cache_data
def load_data():
    try:
        df_symbols = pd.read_parquet("data2/symbol_umap_cluster.parquet")
        df_songs = pd.read_parquet("data/processed_lyrics_with_meaningful_symbols.parquet")
        return df_symbols, df_songs
    except FileNotFoundError as e:
        st.error(f"❌ Không tìm thấy file data: {e}")
        st.info("💡 Đảm bảo các file sau tồn tại:\n- data/symbol_umap_cluster.parquet\n- data/processed_lyrics_with_symbols.parquet")
        st.stop()
    except Exception as e:
        st.error(f"❌ Lỗi khi load data: {e}")
        st.stop()

df_symbols, df_songs = load_data()

# ----------------------
# Load FAISS index - VỚI ERROR HANDLING
# ----------------------
@st.cache_resource
def load_faiss():
    try:
        # Load symbol → cluster
        df_map = pd.read_parquet("data2/symbol_to_cluster_map.parquet")
        symbols = df_map["symbol"].tolist()

        # Load embeddings
        embeddings = np.load("data2/symbol_embeddings.npy").astype("float32")

        # Normalize để dùng cosine similarity
        faiss.normalize_L2(embeddings)

        # Build FAISS index (Inner Product = cosine)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        # Load embedding model
        model = SentenceTransformer("keepitreal/vietnamese-sbert")#sentence-transformers/paraphrase-multilingual-mpnet-base-v2

        return index, symbols, df_map, model
    except FileNotFoundError as e:
        st.error(f"❌ Không tìm thấy file: {e}")
        st.info("💡 Đảm bảo các file sau tồn tại:\n- data/symbol_to_cluster_map.parquet\n- data/symbol_embeddings.npy")
        st.stop()
    except Exception as e:
        st.error(f"❌ Lỗi khi load FAISS: {e}")
        st.stop()

index, symbols, df_map, model = load_faiss()

# ----------------------
# Sidebar
# ----------------------
st.sidebar.header("⚙️ Tùy chọn")

selected_cluster = st.sidebar.selectbox(
    "Chọn cluster biểu tượng",
    sorted(df_symbols["cluster"].unique())
)

query = st.sidebar.text_input(
    "🔍 Nhập biểu tượng (ví dụ: mùa_hè)",
    value="mùa_hè"
)

num_results = st.sidebar.slider(
    "Số bài hát hiển thị",
    min_value=5,
    max_value=50,
    value=10,
    step=5
)

st.sidebar.header("🕸 Network graph")

graph_query = st.sidebar.text_input(
    "Symbol trung tâm (để trống = random)",
    value=query
)

sim_threshold = st.sidebar.slider(
    "Similarity threshold",
    min_value=0.5,
    max_value=0.9,
    value=0.7,
    step=0.05
)

max_nodes = st.sidebar.slider(
    "Max nodes",
    min_value=10,
    max_value=100,
    value=30,
    step=5
)

max_edges = st.sidebar.slider(
    "Max edges",
    min_value=20,
    max_value=200,
    value=80,
    step=10
)

# ----------------------
# UMAP Visualization
# ----------------------
st.subheader("📌 Không gian biểu tượng (UMAP)")

fig = px.scatter(
    df_symbols,
    x="umap_x",
    y="umap_y",
    color=df_symbols["cluster"].astype(str),
    hover_data=["symbol"],
    title="UMAP không gian biểu tượng"
)

st.plotly_chart(fig, use_container_width=True)

# ----------------------
# Cluster detail
# ----------------------
st.subheader(f"🧩 Biểu tượng trong Cluster {selected_cluster}")

cluster_symbols = df_symbols[
    df_symbols["cluster"] == selected_cluster
]["symbol"].tolist()

st.write("**Danh sách biểu tượng:**")
st.write(cluster_symbols)

# ----------------------
# Recommendation (FAISS) - TỐI ƯU HÓA
# ----------------------
st.subheader("🎯 Gợi ý bài hát theo biểu tượng (FAISS)")

# ✅ CACHE KẾT QUẢ RECOMMEND
@st.cache_data(ttl=3600, show_spinner=False)
def recommend_songs_faiss_cached(
    query,
    _index,
    symbols,
    df_map_dict,
    df_songs_dict,
    _model,
    top_k_symbols=10,
    top_k_songs=10
):
    # Convert dict back to DataFrame
    df_map = pd.DataFrame(df_map_dict)
    df_songs = pd.DataFrame(df_songs_dict)
    
    # 1️⃣ Embed query
    q_emb = _model.encode([query], normalize_embeddings=True).astype("float32")

    # 2️⃣ FAISS search
    scores, indices = _index.search(q_emb, top_k_symbols)

    # 3️⃣ Lấy symbol gần nhất
    matched_symbols = [symbols[i] for i in indices[0]]

    # 4️⃣ Lấy cluster liên quan
    target_clusters = df_map[
        df_map["symbol"].isin(matched_symbols)
    ]["cluster"].unique()

    # 5️⃣ TỐI ƯU: Pre-compute mapping & vectorized operations
    symbol_to_cluster = dict(zip(df_map["symbol"], df_map["cluster"]))
    target_cluster_set = set(target_clusters)
    
    def calc_score(song_symbols):
        # Xử lý kiểu dữ liệu
        if isinstance(song_symbols, str):
            try:
                song_symbols = eval(song_symbols)
            except:
                return 0
        
        if not isinstance(song_symbols, (list, tuple, set, np.ndarray)) or len(song_symbols) == 0:
            return 0
        
        # Tính score dựa trên cluster overlap
        song_clusters = {symbol_to_cluster.get(s) for s in song_symbols if s in symbol_to_cluster}
        song_clusters.discard(None)  # Remove None values
        
        return len(song_clusters & target_cluster_set)
    
    # ✅ Apply vectorized thay vì iterrows
    df_songs_copy = df_songs.copy()
    df_songs_copy['temp_score'] = df_songs_copy['symbol_candidates'].apply(calc_score)
    
    # Filter và sort
    top_songs = df_songs_copy[df_songs_copy['temp_score'] > 0].nlargest(top_k_songs, 'temp_score')
    
    song_scores = list(zip(top_songs['title'], top_songs['temp_score']))
    
    return song_scores, matched_symbols

if query.strip():
    with st.spinner('🔍 Đang tìm kiếm bài hát...'):
        rec_songs, matched_symbols = recommend_songs_faiss_cached(
            query,
            index,
            symbols,
            df_map.to_dict('list'),
            df_songs.to_dict('list'),
            model,
            top_k_songs=num_results
        )

    st.write("🔎 **Biểu tượng gần nghĩa với truy vấn:**")
    
    # ✅ Hiển thị matched symbols đẹp hơn
    matched_symbols_display = ", ".join(matched_symbols[:5])
    if len(matched_symbols) > 5:
        matched_symbols_display += f" và {len(matched_symbols) - 5} biểu tượng khác..."
    st.info(matched_symbols_display)

    if rec_songs:
        st.success(f"🎶 Tìm thấy {len(rec_songs)} bài hát:")
        
        # ✅ Hiển thị dạng table đẹp hơn
        result_df = pd.DataFrame(rec_songs, columns=["Bài hát", "Score"])
        result_df.index = range(1, len(result_df) + 1)
        st.dataframe(result_df, use_container_width=True)
    else:
        st.warning("⚠️ Không tìm thấy bài hát phù hợp. Thử giảm similarity threshold hoặc đổi biểu tượng khác.")
else:
    st.info("💡 Nhập biểu tượng ở sidebar để tìm kiếm bài hát.")

# ----------------------
# Network Graph - TỐI ƯU HÓA
# ----------------------
st.subheader("🕸 Mạng lưới biểu tượng (Semantic Network)")

# ✅ LAZY LOADING với checkbox
show_network = st.checkbox("📊 Hiển thị network graph (có thể mất vài giây)", value=False)

if show_network:
    with st.spinner('🕸 Đang tạo network graph...'):
        # ✅ CACHE NETWORK GENERATION
        @st.cache_data(ttl=1800, show_spinner=False)
        def generate_network_cached(
            _index,
            symbols,
            df_map_dict,
            _model,
            query_symbol,
            top_k,
            similarity_threshold,
            max_nodes,
            max_edges
        ):
            df_map = pd.DataFrame(df_map_dict)
            
            net = build_symbol_network(
                index=_index,
                symbols=symbols,
                df_map=df_map,
                model=_model,
                query_symbol=query_symbol if query_symbol and query_symbol.strip() else None,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                max_nodes=max_nodes,
                max_edges=max_edges
            )
            return net.generate_html()
        
        html = generate_network_cached(
            index,
            symbols,
            df_map.to_dict('list'),
            model,
            graph_query,
            10,
            sim_threshold,
            max_nodes,
            max_edges
        )
        
        components.html(html, height=650, scrolling=True)
else:
    st.info("👆 Tick vào ô trên để xem network graph (interactive visualization)")

# ----------------------
# Footer
# ----------------------
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Thống kê")
st.sidebar.metric("Tổng số symbols", len(symbols))
st.sidebar.metric("Tổng số bài hát", len(df_songs))
st.sidebar.metric("Số clusters", df_symbols["cluster"].nunique())