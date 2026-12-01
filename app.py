"""
Streamlit Web Interface for Movie Recommendation System
Powered by Homogeneous GNNs (GCN, GraphSAGE, GAT) and Heterogeneous GNN (HeteroMovieGNN)
trained on real-world Hugging Face MovieLens data.
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from recommender import MovieRecommenderSystem

st.set_page_config(
    page_title="CineGraph: GNN & HeteroGNN Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean professional styling
st.markdown(
    """
<style>
    .main-title {
        font-size: 2.25rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.15rem;
        letter-spacing: -0.02em;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.4rem;
    }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.15rem;
    }
    .movie-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px;
        border-radius: 12px;
        font-size: 0.74rem;
        background-color: #EEF2F6;
        color: #334155;
        font-weight: 500;
    }
    .hetero-badge {
        display: inline-block;
        padding: 3px 9px;
        margin: 2px 0;
        border-radius: 12px;
        font-size: 0.78rem;
        background-color: #EEF2FF;
        color: #4338CA;
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_recommender():
    return MovieRecommenderSystem()


@st.cache_data
def load_results():
    with open('experiment_results.json', 'r') as f:
        results = json.load(f)
    with open('training_histories.json', 'r') as f:
        histories = json.load(f)
    hetero_results = None
    if os.path.exists('hetero_results.json'):
        with open('hetero_results.json', 'r') as f:
            hetero_results = json.load(f)
    return results, histories, hetero_results


rec = load_recommender()
results, histories, hetero_results = load_results()

# Sidebar
st.sidebar.image(
    "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?auto=format&fit=crop&w=400&q=80",
    use_container_width=True,
)
st.sidebar.markdown("## 🎬 **CineGraph GNN Suite**")
st.sidebar.markdown(
    "Graph Neural Network recommendation & link prediction platform trained on "
    "**Hugging Face MovieLens** (`ashraq/movielens_ratings`)."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Interactive Controls")
selected_user_id = st.sidebar.number_input(
    "Select User ID (0 to 1199):",
    min_value=0,
    max_value=rec.n_users - 1,
    value=42,
    step=1,
)

model_options = ["GraphSAGE (Best Rating)", "HeteroGNN (Link Pred)", "GCN", "GAT"]
if rec.hetero_model is None:
    model_options = ["GraphSAGE (Best Rating)", "GCN", "GAT"]

model_choice = st.sidebar.selectbox("Active Recommendation Model:", model_options, index=0)
if "GraphSAGE" in model_choice:
    model_name = "GraphSAGE"
elif "HeteroGNN" in model_choice:
    model_name = "HeteroGNN"
elif "GCN" in model_choice:
    model_name = "GCN"
else:
    model_name = "GAT"

top_k_count = st.sidebar.slider("Number of Recommendations:", min_value=3, max_value=20, value=8, step=1)

if hetero_results:
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🕸️ HeteroGraph Schema")
    nt = hetero_results['schema']['node_types']
    st.sidebar.caption(
        f"**Nodes:** `{nt.get('user', 0):,}` Users • `{nt.get('movie', 0):,}` Movies • `{nt.get('genre', 0)}` Genres\n\n"
        f"**Relations:** `{len(hetero_results['schema']['edge_types'])}` Directed Edge Types\n\n"
        f"**Test ROC-AUC:** `{hetero_results['metrics']['ROC_AUC']:.4f}`"
    )

# Header
st.markdown('<div class="main-title">🎬 CineGraph: GNN & Heterogeneous GNN Recommender</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Empirical Benchmark of GCN, GraphSAGE, GAT & Multi-Relational HeteroGNN on Real Hugging Face Data</div>',
    unsafe_allow_html=True,
)

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎯 Personalized Recommendations",
        "🕸️ Heterogeneous GNN (Link Prediction)",
        "📊 Homogeneous GNN Benchmark",
        "🧠 Architecture & Analysis",
        "🔍 Movie Similarity Explorer",
    ]
)

# ----------------- TAB 1: RECOMMENDATIONS -----------------
with tab1:
    st.markdown(f"### 👤 User #{selected_user_id} Profile & Recommendation Feed")

    col_u1, col_u2 = st.columns([1, 2.2])

    with col_u1:
        st.markdown("#### 📜 User's Top Rated Movies")
        history = rec.get_user_history(selected_user_id)
        if history:
            st.caption(f"User #{selected_user_id} has rated {len(history)} movies in the graph.")
            for item in history[:5]:
                genres_str = " • ".join(item['genres'][:3])
                st.markdown(f"⭐ **{item['rating']:.1f}** | **{item['title']}**")
                st.caption(f"_{genres_str}_")
        else:
            st.info("No rating history available for this user.")

        if rec.hetero_model is not None:
            st.markdown("---")
            st.markdown("#### 🎭 HeteroGNN Latent Genre Affinities")
            g_aff = rec.get_user_genre_preferences_from_hetero(selected_user_id, top_k=5)
            for ga in g_aff:
                st.markdown(
                    f'<span class="hetero-badge">{ga["genre"]} ({ga["affinity"]:.2f})</span>',
                    unsafe_allow_html=True,
                )

    with col_u2:
        st.markdown(f"#### 🎯 Top-{top_k_count} Recommendations ({model_choice})")
        recs = rec.recommend_for_user(selected_user_id, model_name=model_name, top_k=top_k_count)

        grid_cols = st.columns(4)
        for i, item in enumerate(recs):
            col = grid_cols[i % 4]
            with col:
                st.markdown('<div class="movie-card">', unsafe_allow_html=True)
                poster_url = item.get('poster')
                if poster_url and isinstance(poster_url, str) and poster_url.startswith('http'):
                    st.image(poster_url, use_container_width=True)
                else:
                    st.image("https://via.placeholder.com/300x450?text=No+Poster", use_container_width=True)

                st.markdown(f"**{item['title']}**")
                if 'link_probability' in item:
                    st.markdown(
                        f"🔗 **Link Prob: {item['link_probability']*100:.1f}%** "
                        f"_(Affinity: {item['predicted_rating']:.2f})_"
                    )
                else:
                    st.markdown(f"✨ **Score: {item['predicted_rating']:.2f} / 5.0**")

                genres_html = " ".join([f'<span class="badge">{g}</span>' for g in item['genres'][:2]])
                st.markdown(genres_html, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"### 🔄 Cross-Model Comparison for User #{selected_user_id}")
    st.caption("Compare top recommendations generated across Homogeneous & Heterogeneous GNN architectures:")

    compare_models = ["GraphSAGE", "HeteroGNN", "GCN", "GAT"] if rec.hetero_model is not None else ["GraphSAGE", "GCN", "GAT"]
    m_cols = st.columns(len(compare_models))

    for c, m in zip(m_cols, compare_models):
        with c:
            tag = " ⭐" if m == "GraphSAGE" else (" 🕸️" if m == "HeteroGNN" else "")
            st.markdown(f"#### {m}{tag}")
            m_recs = rec.recommend_for_user(selected_user_id, model_name=m, top_k=5)
            for idx, r in enumerate(m_recs, 1):
                st.markdown(f"**{idx}. {r['title']}**")
                if 'link_probability' in r:
                    st.caption(f"Link Prob: `{r['link_probability']*100:.1f}%` | {', '.join(r['genres'][:2])}")
                else:
                    st.caption(f"Score: `{r['predicted_rating']:.2f}` | {', '.join(r['genres'][:2])}")

# ----------------- TAB 2: HETEROGENEOUS GNN (LINK PREDICTION) -----------------
with tab2:
    st.markdown("### 🕸️ Heterogeneous Graph & Multi-Relational `HeteroMovieGNN`")
    st.caption(
        "Built with PyTorch Geometric `HeteroData` and `HeteroConv` combining `SAGEConv` (collaborative edges) "
        "and multi-head `GATConv` (genre ontology & preference edges) for Link Prediction."
    )

    if hetero_results is None:
        st.warning("Heterogeneous GNN results (`hetero_results.json`) not found. Run `python train_hetero.py` first.")
    else:
        hm = hetero_results['metrics']
        schema = hetero_results['schema']

        # KPI Cards
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        kpis = [
            (k1, "Test ROC-AUC", f"{hm['ROC_AUC']:.4f}"),
            (k2, "Test PR-AUC", f"{hm['PR_AUC']:.4f}"),
            (k3, "Accuracy", f"{hm['Accuracy']*100:.2f}%"),
            (k4, "F1-Score", f"{hm['F1']:.4f}"),
            (k5, "Test NDCG@10", f"{hm['NDCG@10']:.4f}"),
            (k6, "Train Time", f"{hm['TrainingTime_sec']:.1f}s"),
        ]
        for col, lbl, val in kpis:
            with col:
                st.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                    f'<div class="kpi-value">{val}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("")

        # Schema Overview
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("#### 🧩 Heterogeneous Node Types (3 Types)")
            node_rows = [
                {
                    "Node Type": ntype,
                    "Count": f"{count:,}",
                    "Input Feature Dim": schema['node_feature_dims'][ntype],
                    "Features Description": (
                        "Train activity, mean/std rating, 19-dim genre affinity"
                        if ntype == "user"
                        else (
                            "19-dim multi-hot genre, train popularity, mean rating"
                            if ntype == "movie"
                            else "19-dim identity one-hot, genre frequency, mean rating"
                        )
                    ),
                }
                for ntype, count in schema['node_types'].items()
            ]
            st.dataframe(pd.DataFrame(node_rows), use_container_width=True, hide_index=True)

        with sc2:
            st.markdown("#### 🔗 Heterogeneous Edge Types (6 Directed Relations)")
            edge_rows = [
                {
                    "Relation": rel,
                    "Edge Count": f"{cnt:,}",
                    "PyG Layer": "SAGEConv" if "rates" in rel else "GATConv (2 heads)",
                }
                for rel, cnt in schema['edge_types'].items()
            ]
            st.dataframe(pd.DataFrame(edge_rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### 📈 Link Prediction Evaluation & Latent Embedding Visualizations")

        v_col1, v_col2 = st.columns(2)
        with v_col1:
            st.markdown("**1. Training BCE Loss & Validation ROC-AUC**")
            fig_h1, ax_l = plt.subplots(figsize=(6, 3.8))
            hist_h = hetero_results['history']
            l1 = ax_l.plot(hist_h['epoch'], hist_h['train_loss'], color='#2563EB', linewidth=2.2, label='Train BCE Loss')
            ax_l.set_xlabel('Epoch')
            ax_l.set_ylabel('BCE Loss', color='#2563EB')
            ax_l.tick_params(axis='y', labelcolor='#2563EB')

            ax_r = ax_l.twinx()
            l2 = ax_r.plot(
                hist_h['epoch'], hist_h['val_roc_auc'], color='#10B981', linewidth=2.2, linestyle='--', label='Val ROC-AUC'
            )
            ax_r.set_ylabel('Validation ROC-AUC', color='#10B981')
            ax_r.tick_params(axis='y', labelcolor='#10B981')
            ax_r.set_ylim(0.5, 1.0)
            lines = l1 + l2
            ax_l.legend(lines, [l.get_label() for l in lines], loc='center right')
            ax_l.grid(True, linestyle='--', alpha=0.4)
            st.pyplot(fig_h1)

        with v_col2:
            st.markdown("**2. Test ROC Curve & Precision-Recall Curve**")
            fig_h2, ax_roc = plt.subplots(figsize=(6, 3.8))
            curves = hetero_results['curves']
            ax_roc.plot(curves['fpr'], curves['tpr'], color='#6366F1', linewidth=2.2, label=f"ROC (AUC = {hm['ROC_AUC']:.4f})")
            ax_roc.plot(
                curves['pr_recall'],
                curves['pr_precision'],
                color='#F59E0B',
                linewidth=2.2,
                label=f"PR (AP = {hm['PR_AUC']:.4f})",
            )
            ax_roc.plot([0, 1], [0, 1], color='#94A3B8', linestyle=':', label='Random')
            ax_roc.set_xlabel('False Positive Rate / Recall')
            ax_roc.set_ylabel('True Positive Rate / Precision')
            ax_roc.legend(loc='lower left')
            ax_roc.grid(True, linestyle='--', alpha=0.4)
            st.pyplot(fig_h2)

        v_col3, v_col4 = st.columns(2)
        with v_col3:
            st.markdown("**3. Test Confusion Matrix (40,060 Pos/Neg Pairs)**")
            cm_arr = np.array(hm['ConfusionMatrix'])
            fig_h3, ax_cm = plt.subplots(figsize=(6, 3.8))
            ax_cm.imshow(cm_arr, cmap='Blues')
            ax_cm.set_xticks([0, 1])
            ax_cm.set_yticks([0, 1])
            ax_cm.set_xticklabels(['Pred Neg (0)', 'Pred Pos (1)'])
            ax_cm.set_yticklabels(['True Neg (0)', 'True Pos (1)'])
            thresh = cm_arr.max() / 2.0
            for i in range(2):
                for j in range(2):
                    pct = cm_arr[i, j] / np.sum(cm_arr) * 100.0
                    ax_cm.text(
                        j,
                        i,
                        f"{cm_arr[i, j]:,}\n({pct:.1f}%)",
                        ha='center',
                        va='center',
                        color='white' if cm_arr[i, j] > thresh else '#0F172A',
                        fontweight='bold',
                    )
            st.pyplot(fig_h3)

        with v_col4:
            st.markdown("**4. 2D PCA of Learned Movie & Genre Embeddings**")
            pca_info = hetero_results['pca']
            m_coords = np.array(pca_info['movie_coords'])
            g_coords = np.array(pca_info['genre_coords'])
            ev = pca_info['explained_variance']

            top_genres = ['Drama', 'Comedy', 'Action', 'Thriller', 'Documentary', 'Sci-Fi']
            palette = ['#3B82F6', '#10B981', '#EF4444', '#8B5CF6', '#F59E0B', '#06B6D4']

            fig_h4, ax_pca = plt.subplots(figsize=(6, 3.8))
            for g_name, col in zip(top_genres, palette):
                mask = [g_name in rec.movie_meta.get(m_i, {}).get('genres', []) for m_i in range(len(m_coords))]
                mask_arr = np.array(mask)
                if np.any(mask_arr):
                    ax_pca.scatter(m_coords[mask_arr, 0], m_coords[mask_arr, 1], c=col, alpha=0.45, s=14, label=g_name)

            ax_pca.scatter(g_coords[:, 0], g_coords[:, 1], c='#0F172A', marker='*', s=120, zorder=5, label='Genre Anchor')
            for g_idx, g_name in enumerate(rec.all_genres):
                if g_name in top_genres and g_idx < len(g_coords):
                    ax_pca.annotate(
                        g_name,
                        (g_coords[g_idx, 0], g_coords[g_idx, 1]),
                        xytext=(4, 4),
                        textcoords='offset points',
                        fontsize=8,
                        fontweight='bold',
                    )
            ax_pca.set_xlabel(f"PC1 ({ev[0]*100:.1f}% var)")
            ax_pca.set_ylabel(f"PC2 ({ev[1]*100:.1f}% var)")
            ax_pca.legend(loc='best', fontsize=7.5, ncol=2)
            ax_pca.grid(True, linestyle='--', alpha=0.35)
            st.pyplot(fig_h4)

        # Ranking summary bar
        st.markdown("#### 🎯 Held-Out Candidate Ranking Performance (`HeteroMovieGNN`)")
        rk_df = pd.DataFrame(
            [
                {
                    "Precision@10": hm['Precision@10'],
                    "Recall@10": hm['Recall@10'],
                    "NDCG@10": hm['NDCG@10'],
                    "HitRate@10": hm['HitRate@10'],
                    "Precision (Binary)": hm['Precision'],
                    "Recall (Binary)": hm['Recall'],
                }
            ],
            index=["HeteroMovieGNN"],
        )
        st.dataframe(rk_df.style.format("{:.4f}"), use_container_width=True)

# ----------------- TAB 3: HOMOGENEOUS GNN BENCHMARK -----------------
with tab3:
    st.markdown("### 🏆 Homogeneous GNN Evaluation on Test Split (20,030 interactions)")
    st.caption(
        "GCN, GraphSAGE, and GAT trained under identical conditions: same split, seed (42), learning rate (0.005), and 35 epochs."
    )

    df_metrics = pd.DataFrame(results).T
    df_display = df_metrics[
        ['RMSE', 'MAE', 'Precision@10', 'Recall@10', 'NDCG@10', 'HitRate@10', 'TrainingTime_sec']
    ].copy()

    st.dataframe(
        df_display.style.highlight_min(subset=['RMSE', 'MAE', 'TrainingTime_sec'], color='#DCFCE7')
        .highlight_max(subset=['Precision@10', 'Recall@10', 'NDCG@10', 'HitRate@10'], color='#DCFCE7')
        .format("{:.4f}"),
        use_container_width=True,
    )
    st.markdown("> **Highlight Guide:** Green cells mark the winning model for each metric.")

    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("#### 📉 Rating Prediction Error (Lower is Better)")
        fig1, ax1 = plt.subplots(figsize=(6, 3.8))
        x = np.arange(len(df_metrics))
        width = 0.35
        ax1.bar(x - width / 2, df_metrics['RMSE'], width, label='RMSE', color='#3B82F6')
        ax1.bar(x + width / 2, df_metrics['MAE'], width, label='MAE', color='#93C5FD')
        ax1.set_ylabel('Error')
        ax1.set_xticks(x)
        ax1.set_xticklabels(df_metrics.index)
        ax1.set_ylim(0, 1.2)
        ax1.legend()
        ax1.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig1)

    with col_chart2:
        st.markdown("#### 📈 Top-10 Ranking Quality (Higher is Better)")
        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        width = 0.25
        ax2.bar(x - width, df_metrics['Precision@10'], width, label='Precision@10', color='#10B981')
        ax2.bar(x, df_metrics['Recall@10'], width, label='Recall@10', color='#06B6D4')
        ax2.bar(x + width, df_metrics['NDCG@10'], width, label='NDCG@10', color='#8B5CF6')
        ax2.set_ylabel('Score')
        ax2.set_xticks(x)
        ax2.set_xticklabels(df_metrics.index)
        ax2.set_ylim(0, 1.0)
        ax2.legend()
        ax2.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig2)

    st.markdown("#### ⏱️ Training Convergence Curves Across Epochs")
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 3.8))
    colors = {'GCN': '#3B82F6', 'GraphSAGE': '#10B981', 'GAT': '#F59E0B'}
    for m in ['GCN', 'GraphSAGE', 'GAT']:
        epochs = histories[m]['epoch']
        ax3a.plot(epochs, histories[m]['train_loss'], label=m, color=colors[m], linewidth=2)
        ax3b.plot(epochs, histories[m]['val_rmse'], label=m, color=colors[m], linewidth=2)

    ax3a.set_title('Training MSE Loss')
    ax3a.set_xlabel('Epoch')
    ax3a.set_ylabel('Loss')
    ax3a.legend()
    ax3a.grid(True, linestyle='--', alpha=0.5)

    ax3b.set_title('Validation RMSE')
    ax3b.set_xlabel('Epoch')
    ax3b.set_ylabel('RMSE')
    ax3b.legend()
    ax3b.grid(True, linestyle='--', alpha=0.5)
    st.pyplot(fig3)

# ----------------- TAB 4: ANALYSIS -----------------
with tab4:
    st.markdown("### 🧠 Technical Analysis: Homogeneous & Heterogeneous GNN Findings")

    st.markdown(
        """
    #### 🥇 1. Homogeneous Rating Benchmark Winner: **GraphSAGE**
    * **Lowest RMSE (0.8856)**: 8.3% improvement over GCN (0.9655) and 10.1% improvement over GAT (0.9854).
    * **Highest NDCG@10 (0.8213)** and **Fastest Convergence (31.05s)**.
    * **Why**: GraphSAGE decouples the central node's self-transformation ($W_1$) from the neighborhood aggregation ($W_2$), preventing high-degree hubs from over-smoothing a user's unique latent preferences.

    ---

    #### 🕸️ 2. Multi-Relational `HeteroMovieGNN` Architecture (Link Prediction)
    Unlike homogeneous bipartite graphs where every edge shares a single semantic meaning, **`HeteroMovieGNN`** models **3 distinct node types** (`user`, `movie`, `genre`) connected by **6 directed relation types**:
    1. **Collaborative Filtering Relations**: `('user', 'rates', 'movie')` & `('movie', 'rev_rates', 'user')` via **`SAGEConv`** (preserves ego features on high-degree user/movie hubs).
    2. **Ontology Relations**: `('movie', 'belongs_to', 'genre')` & `('genre', 'has_movie', 'movie')` via **multi-head `GATConv`** (learns how strongly each genre characterizes a film).
    3. **Preference Relations**: `('user', 'prefers', 'genre')` & `('genre', 'preferred_by', 'user')` via **multi-head `GATConv`** (explicitly links users to their favorite genres, creating 2-hop `user → genre → movie` semantic paths!).

    This explicit semantic metapath routing allows the heterogeneous model to infer user-movie affinity even for sparse items through shared genre anchor nodes.
    """
    )

# ----------------- TAB 5: SIMILARITY EXPLORER -----------------
with tab5:
    st.markdown("### 🔍 Latent Space Movie Similarity Explorer")
    st.caption(
        "Inspect how each GNN architecture positions movies in embedding space based on collaborative ratings and genre topology."
    )

    all_movie_titles = [rec.movie_meta[i]['title'] for i in range(rec.n_movies) if i in rec.movie_meta]
    selected_movie_title = st.selectbox("Select a Movie to Find Similar Titles:", sorted(all_movie_titles), index=0)

    target_idx = None
    for idx, meta in rec.movie_meta.items():
        if meta.get('title') == selected_movie_title:
            target_idx = idx
            break

    if target_idx is not None:
        target_meta = rec.movie_meta[target_idx]
        t_col1, t_col2 = st.columns([1, 4])
        with t_col1:
            if target_meta.get('poster') and target_meta['poster'].startswith('http'):
                st.image(target_meta['poster'], width=150)
        with t_col2:
            st.markdown(f"#### {target_meta['title']}")
            st.markdown(f"**Genres:** {', '.join(target_meta['genres'])}")
            st.caption(f"Internal Graph Movie Index: `{target_idx}` | MovieID: `{target_meta['movie_id']}`")

        st.markdown("---")
        st.markdown("#### 🌟 Most Similar Movies in Learned Embedding Space (Cosine Similarity):")

        sim_models = ["GraphSAGE", "HeteroGNN", "GCN", "GAT"] if rec.hetero_model is not None else ["GraphSAGE", "GCN", "GAT"]
        sim_cols = st.columns(len(sim_models))
        for col, m_name in zip(sim_cols, sim_models):
            with col:
                st.markdown(f"##### {m_name}")
                similars = rec.get_similar_movies(target_idx, model_name=m_name, top_k=5)
                for s in similars:
                    st.markdown(f"• **{s['title']}**")
                    st.caption(f"Similarity: `{s['similarity']:.3f}` | {', '.join(s['genres'][:2])}")
