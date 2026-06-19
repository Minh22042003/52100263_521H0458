from pyvis.network import Network
import numpy as np

def build_symbol_network(
    index,
    symbols,
    df_map,
    model,
    query_symbol=None,
    top_k=10,
    similarity_threshold=0.7,
    max_nodes=50,
    max_edges=100
):

    # Khởi tạo network
    net = Network(
        height="600px",
        width="100%",
        bgcolor="#ffffff",
        font_color="black"
    )

    net.force_atlas_2based()

    # ✅ TỐI ƯU 1: Pre-compute symbol to cluster mapping
    # Tránh .loc() trong loop (chậm nhất - O(n) mỗi lần)
    symbol_to_cluster = dict(zip(df_map["symbol"], df_map["cluster"]))

    # ------------------
    # Chọn seed symbols
    # ------------------
    if query_symbol and query_symbol in symbols:
        # Tìm index của query symbol
        query_idx = symbols.index(query_symbol)
        
        # Encode và tìm top_k neighbors
        q_emb = model.encode([query_symbol], normalize_embeddings=True).astype("float32")
        scores, indices = index.search(q_emb, top_k)
        seed_indices = indices[0]
        
        # Đảm bảo query symbol được thêm vào
        if query_idx not in seed_indices:
            seed_indices = np.insert(seed_indices, 0, query_idx)
    else:
        # ✅ TỐI ƯU 2: Giảm sample size cho graph tổng quát
        sample_size = min(15, len(symbols))  # Giảm từ 30 xuống 15
        seed_indices = np.random.choice(len(symbols), size=sample_size, replace=False)

    added_nodes = set()
    edges_list = []  # ✅ TỐI ƯU 3: Collect edges trước, sort sau

    # ------------------
    # Build graph
    # ------------------
    for seed_idx in seed_indices:
        i = int(seed_idx)  # Ensure integer
        
        if i >= len(symbols):
            continue
            
        sym_i = symbols[i]
        
        # ✅ TỐI ƯU 4: Sử dụng dict lookup thay vì .loc (O(1) vs O(n))
        cluster_i = symbol_to_cluster.get(sym_i)
        if cluster_i is None:
            continue

        # Thêm node trung tâm
        if sym_i not in added_nodes:
            # Highlight query symbol nếu có
            is_query = (query_symbol and sym_i == query_symbol)
            
            net.add_node(
                sym_i,
                label=sym_i,
                title=f"Cluster {cluster_i}" + (" (Query)" if is_query else ""),
                group=int(cluster_i),
                size=25 if is_query else 15,
                color="#FF6B6B" if is_query else None  # Red for query
            )
            added_nodes.add(sym_i)

        # ✅ Kiểm tra max_nodes sớm
        if len(added_nodes) >= max_nodes:
            break

        # ✅ TỐI ƯU 5: Search neighbors hiệu quả
        try:
            emb_i = index.reconstruct(i).reshape(1, -1)
            scores, neighbors = index.search(emb_i, top_k)
        except Exception as e:
            print(f"Warning: Could not reconstruct embedding for {sym_i}: {e}")
            continue

        for score, j in zip(scores[0], neighbors[0]):
            j = int(j)
            
            # Filter theo threshold
            if score < similarity_threshold:
                continue
            
            # Skip self-loops
            if i == j:
                continue
            
            if j >= len(symbols):
                continue

            sym_j = symbols[j]
            cluster_j = symbol_to_cluster.get(sym_j)
            
            if cluster_j is None:
                continue

            # ✅ TỐI ƯU 6: Kiểm tra max_nodes trước khi add
            if sym_j not in added_nodes:
                if len(added_nodes) >= max_nodes:
                    continue
                
                net.add_node(
                    sym_j,
                    label=sym_j,
                    title=f"Cluster {cluster_j}",
                    group=int(cluster_j),
                    size=12
                )
                added_nodes.add(sym_j)

            # ✅ TỐI ƯU 7: Collect edges với score để sort sau
            # Tránh duplicate edges (vô hướng)
            edge_key = tuple(sorted([sym_i, sym_j]))
            edges_list.append({
                'key': edge_key,
                'from': sym_i,
                'to': sym_j,
                'score': float(score)
            })

    # ✅ TỐI ƯU 8: Remove duplicate edges và chỉ giữ top edges
    # Group by edge_key và chỉ giữ score cao nhất
    unique_edges = {}
    for edge in edges_list:
        key = edge['key']
        if key not in unique_edges or edge['score'] > unique_edges[key]['score']:
            unique_edges[key] = edge
    
    edges_list = list(unique_edges.values())
    
    # Sort và limit số lượng edges
    if len(edges_list) > max_edges:
        edges_list = sorted(edges_list, key=lambda x: x['score'], reverse=True)[:max_edges]

    # Thêm edges vào network
    for edge in edges_list:
        net.add_edge(
            edge['from'],
            edge['to'],
            value=edge['score'] * 10,  # Scale để edge rõ hơn
            title=f"similarity={edge['score']:.3f}",
            color={'color': '#95a5a6', 'highlight': '#3498db'}
        )

    # ✅ TỐI ƯU 9: Cấu hình physics cho render nhanh & đẹp hơn
    net.set_options("""
    {
        "physics": {
            "forceAtlas2Based": {
                "gravitationalConstant": -50,
                "centralGravity": 0.01,
                "springLength": 200,
                "springConstant": 0.08,
                "damping": 0.4,
                "avoidOverlap": 0.5
            },
            "maxVelocity": 50,
            "minVelocity": 0.1,
            "solver": "forceAtlas2Based",
            "timestep": 0.35,
            "stabilization": {
                "enabled": true,
                "iterations": 150,
                "updateInterval": 25
            }
        },
        "interaction": {
            "hover": true,
            "tooltipDelay": 100,
            "navigationButtons": true,
            "keyboard": true
        },
        "nodes": {
            "font": {
                "size": 14,
                "face": "arial"
            },
            "borderWidth": 2,
            "borderWidthSelected": 4
        },
        "edges": {
            "smooth": {
                "type": "continuous",
                "forceDirection": "none"
            },
            "width": 2
        }
    }
    """)

    return net