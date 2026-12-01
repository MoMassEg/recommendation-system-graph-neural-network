# 🎬 CineGraph: Homogeneous & Heterogeneous GNNs for Movie Recommendation
### Benchmarking GCN, GraphSAGE, GAT & Multi-Relational HeteroMovieGNN on Hugging Face Real-World Graph Data

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.14%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/PyG-torch__geometric-3C2179?style=for-the-badge&logo=pyg&logoColor=white" alt="PyG" />
  <img src="https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace" />
  <img src="https://img.shields.io/badge/Streamlit-1.65-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

---

## 📌 Executive Summary

**CineGraph** is an end-to-end Graph Neural Network (GNN) recommendation and link-prediction platform built on real-world MovieLens interaction data from Hugging Face ([`ashraq/movielens_ratings`](https://huggingface.co/datasets/ashraq/movielens_ratings)).

It spans **two complementary graph paradigms**:
1. **Homogeneous Bipartite Rating Benchmark (`GCN`, `GraphSAGE`, `GAT`)**: Predicts explicit ratings (`[0.5, 5.0]`) and top-10 rankings across 200,295 user-movie interactions.
2. **Heterogeneous Multi-Relational Link Prediction (`HeteroMovieGNN`)**: Constructs a PyTorch Geometric `HeteroData` graph with **3 distinct node types** (`user`, `movie`, `genre`) and **6 directed relation types**, trained with `HeteroConv` (`SAGEConv` + multi-head `GATConv`) for user-movie link prediction.
3. **Interactive Streamlit Web Application**: Provides personalized recommendations with movie posters, side-by-side model comparisons, heterogeneous link prediction diagnostics, and latent embedding similarity search.

---

## 🕸️ Part 1: Heterogeneous Graph & `HeteroMovieGNN` (Link Prediction)

### 1. Heterogeneous Graph Schema (`torch_geometric.data.HeteroData`)

| Component | Details | Count / Shape |
| :--- | :--- | :---: |
| **Node Type: `user`** | Train activity, mean/std rating, 19-dim genre affinity profile | `1,200` nodes (`22-dim`) |
| **Node Type: `movie`** | 19-dim multi-hot genres, train popularity, train mean rating | `1,500` nodes (`21-dim`) |
| **Node Type: `genre`** | 19-dim identity one-hot, genre movie frequency, mean rating | `19` nodes (`21-dim`) |
| **Edge: `(user, rates, movie)` & `rev_rates`** | Collaborative rating interactions (training split only) | `160,236` each |
| **Edge: `(movie, belongs_to, genre)` & `has_movie`** | Structural movie-to-genre ontology edges | `3,039` each |
| **Edge: `(user, prefers, genre)` & `preferred_by`** | Semantic preference links (train mean rating $\ge 3.5$, count $\ge 2$) | `8,562` each |

### 2. `HeteroMovieGNN` Architecture

`HeteroMovieGNN` uses stacked **`HeteroConv`** layers with relation-specific convolutions, per-type `LayerNorm`, residual skip connections, and an MLP link predictor:
* **`SAGEConv`** on collaborative `rates` / `rev_rates` edges to prevent over-smoothing on high-degree user/movie hubs.
* **Multi-head `GATConv`** (`heads=2`) on `belongs_to` / `has_movie` and `prefers` / `preferred_by` edges to weight genre semantics dynamically.
* **Zero-Leakage Link Prediction**: Trained with `BCEWithLogitsLoss` and dynamic collision-free negative sampling per epoch.

### 3. Link Prediction Evaluation Results (Test Split: 20,030 Pos + 20,030 Neg)

| ROC-AUC | PR-AUC (AP) | Accuracy | Precision | Recall | F1-Score | Precision@10 | NDCG@10 | HitRate@10 | Train Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.8347** | **0.8358** | **75.71%** | **0.7732** | **0.7278** | **0.7498** | **0.7853** | **0.8389** | **0.9992** | `90.57s` |

![Heterogeneous GNN Evaluation Plots](hetero_evaluation_plots.png)

---

## 🏆 Part 2: Homogeneous Benchmark Results (`GCN`, `GraphSAGE`, `GAT`)

All three homogeneous models were evaluated on the held-out test split (**20,030 interactions**) under identical conditions (Random Seed `42`, 35 Epochs, Learning Rate `0.005`, Weight Decay $10^{-5}$, embedding dimension $d=64$).

| Model | Test RMSE (↓) | Test MAE (↓) | Precision@10 (↑) | Recall@10 (↑) | NDCG@10 (↑) | HitRate@10 (↑) | Training Time (s) (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **GraphSAGE** | **0.8856** | **0.6570** | **0.6649** | **0.7573** | **0.8213** | 0.9975 | **31.05s** |
| 🥈 **GCN** | 0.9655 | 0.7402 | 0.6411 | 0.7340 | 0.7860 | **0.9983** | 34.16s |
| 🥉 **GAT** | 0.9854 | 0.7631 | 0.6607 | 0.7554 | 0.8019 | 0.9958 | 42.47s |

* **Why GraphSAGE Won**: GraphSAGE separates the central node transformation ($W_1$) from the collaborative neighborhood aggregation ($W_2$), preventing high-degree hub nodes from over-smoothing a user's unique latent preferences.

---

## 📁 Repository Structure

```plaintext
├── app.py                        # Streamlit interactive web interface (5 tabs)
├── models.py                     # Homogeneous GCN, GraphSAGE, and GAT models
├── data_loader.py                # Hugging Face MovieLens data ingestion & graph splits
├── train_eval.py                 # Homogeneous GNN training & benchmark pipeline
├── hetero_data.py                # HeteroData builder (3 node types, 6 edge types)
├── hetero_model.py               # HeteroMovieGNN (HeteroConv: SAGEConv + GATConv)
├── train_hetero.py               # Heterogeneous Link Prediction training & plotting
├── recommender.py                # Unified inference engine (all 4 models)
├── hetero_evaluation_plots.png   # 2x2 Link Prediction diagnostic visualizations
├── hetero_results.json           # HeteroMovieGNN test metrics, curves, and PCA coords
├── experiment_results.json       # Homogeneous GNN benchmark metrics
├── training_histories.json       # Homogeneous GNN training convergence logs
├── requirements.txt              # Dependency specification
├── .gitignore                    # Git ignore rules
└── checkpoints/                  # Saved best model checkpoints
    ├── graphsage_best.pt
    ├── gcn_best.pt
    ├── gat_best.pt
    └── hetero_gnn_best.pt
```

---

## 🚀 Getting Started

### 1. Clone & Install
```bash
git clone https://github.com/MoMassEg/recommendation-system-graph-neural-network.git
cd recommendation-system-graph-neural-network
pip install -r requirements.txt
```

### 2. Launch the Web Application
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

### 3. (Optional) Re-train Models from Scratch
```bash
# 1. Prepare homogeneous graph & train GCN, GraphSAGE, GAT
python data_loader.py
python train_eval.py

# 2. Construct heterogeneous graph & train HeteroMovieGNN
python hetero_data.py
python train_hetero.py
```

---

## 👨‍💻 Author & License

* **Author**: [Mohamed Shabaan (MoMassEg)](https://github.com/MoMassEg)
* **Dataset**: [`ashraq/movielens_ratings`](https://huggingface.co/datasets/ashraq/movielens_ratings)
* **License**: MIT License
