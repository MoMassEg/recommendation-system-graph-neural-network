"""
Training, Evaluation, and Visualization Pipeline for Heterogeneous GNN (HeteroMovieGNN).
Task: Link Prediction on ('user', 'rates', 'movie') in a 3-node-type, 6-edge-type HeteroData graph.

Evaluates:
- ROC-AUC, PR-AUC (Average Precision), Accuracy, Precision, Recall, F1-Score, Confusion Matrix
- Ranking Metrics on Test Candidate Pool: Precision@10, Recall@10, NDCG@10, HitRate@10
- Saves checkpoint, JSON metrics/curves, and publication-grade matplotlib visualizations.
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.decomposition import PCA

from hetero_data import build_hetero_movielens_graph, sample_negative_edges
from hetero_model import HeteroMovieGNN


def evaluate_link_prediction(model, x_dict, edge_index_dict, pos_edge_index, neg_edge_index, k=10):
    """Evaluate link prediction classification + ranking metrics on pos/neg edge splits."""
    model.eval()
    with torch.no_grad():
        z_dict = model.encode(x_dict, edge_index_dict)
        h_u = z_dict['user']
        h_m = z_dict['movie']

        all_edges = torch.cat([pos_edge_index, neg_edge_index], dim=1)
        labels = np.concatenate(
            [
                np.ones(pos_edge_index.shape[1], dtype=np.int32),
                np.zeros(neg_edge_index.shape[1], dtype=np.int32),
            ]
        )

        # Predict in chunks to keep memory footprint low
        probs_list = []
        chunk_size = 16384
        for i in range(0, all_edges.shape[1], chunk_size):
            u_chunk = all_edges[0, i : i + chunk_size]
            m_chunk = all_edges[1, i : i + chunk_size]
            probs_list.append(model.predict_probs(h_u[u_chunk], h_m[m_chunk]).cpu().numpy())

        probs = np.concatenate(probs_list, axis=0)
        preds_bin = (probs >= 0.5).astype(np.int32)

        roc_auc = float(roc_auc_score(labels, probs))
        pr_auc = float(average_precision_score(labels, probs))
        acc = float(accuracy_score(labels, preds_bin))
        prec = float(precision_score(labels, preds_bin, zero_division=0))
        rec = float(recall_score(labels, preds_bin, zero_division=0))
        f1 = float(f1_score(labels, preds_bin, zero_division=0))
        cm = confusion_matrix(labels, preds_bin).tolist()

        # Per-user Top-K ranking metrics across positive + negative test candidate links
        u_all = all_edges[0].cpu().numpy()
        user_dict = {}
        for u, lbl, sc in zip(u_all, labels, probs):
            if u not in user_dict:
                user_dict[u] = {'labels': [], 'scores': []}
            user_dict[u]['labels'].append(lbl)
            user_dict[u]['scores'].append(sc)

        prec_k_list, rec_k_list, ndcg_k_list, hr_k_list = [], [], [], []
        for u, d in user_dict.items():
            u_labels = np.array(d['labels'])
            u_scores = np.array(d['scores'])
            n_pos = int(np.sum(u_labels))
            if n_pos == 0:
                continue
            top_idx = np.argsort(u_scores)[::-1][:k]
            top_rel = u_labels[top_idx]

            prec_k_list.append(np.sum(top_rel) / k)
            rec_k_list.append(np.sum(top_rel) / n_pos)
            hr_k_list.append(1.0 if np.sum(top_rel) > 0 else 0.0)

            dcg = sum(1.0 / np.log2(r + 2) for r, rel in enumerate(top_rel) if rel == 1)
            idcg = sum(1.0 / np.log2(r + 2) for r in range(min(k, n_pos)))
            ndcg_k_list.append((dcg / idcg) if idcg > 0 else 0.0)

        metrics = {
            'ROC_AUC': roc_auc,
            'PR_AUC': pr_auc,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1': f1,
            'ConfusionMatrix': cm,
            'Precision@10': float(np.mean(prec_k_list)) if prec_k_list else 0.0,
            'Recall@10': float(np.mean(rec_k_list)) if rec_k_list else 0.0,
            'NDCG@10': float(np.mean(ndcg_k_list)) if ndcg_k_list else 0.0,
            'HitRate@10': float(np.mean(hr_k_list)) if hr_k_list else 0.0,
        }

        return metrics, labels, probs, z_dict


def generate_evaluation_plots(history, labels, probs, cm, z_dict, movie_meta, all_genres, save_path='hetero_evaluation_plots.png'):
    """Generate a 2x2 publication-grade diagnostic visualization figure."""
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # 1. Training Loss & Validation ROC-AUC
    ax1 = axes[0, 0]
    epochs = history['epoch']
    l1 = ax1.plot(epochs, history['train_loss'], color='#2563EB', linewidth=2.2, label='Train BCE Loss')
    ax1.set_xlabel('Epoch', fontsize=10)
    ax1.set_ylabel('BCE Loss', color='#2563EB', fontsize=10)
    ax1.tick_params(axis='y', labelcolor='#2563EB')

    ax1_twin = ax1.twinx()
    l2 = ax1_twin.plot(epochs, history['val_roc_auc'], color='#10B981', linewidth=2.2, linestyle='--', label='Val ROC-AUC')
    ax1_twin.set_ylabel('Validation ROC-AUC', color='#10B981', fontsize=10)
    ax1_twin.tick_params(axis='y', labelcolor='#10B981')
    ax1_twin.set_ylim(0.5, 1.0)

    lines = l1 + l2
    lbls = [l.get_label() for l in lines]
    ax1.legend(lines, lbls, loc='center right')
    ax1.set_title('Training Loss & Validation ROC-AUC Convergence', fontsize=11, fontweight='bold')

    # 2. ROC & Precision-Recall Curves
    ax2 = axes[0, 1]
    fpr, tpr, _ = roc_curve(labels, probs)
    prec_curve, rec_curve, _ = precision_recall_curve(labels, probs)
    roc_auc_val = roc_auc_score(labels, probs)
    pr_auc_val = average_precision_score(labels, probs)

    ax2.plot(fpr, tpr, color='#6366F1', linewidth=2.2, label=f'ROC Curve (AUC = {roc_auc_val:.4f})')
    ax2.plot(rec_curve, prec_curve, color='#F59E0B', linewidth=2.2, label=f'PR Curve (AP = {pr_auc_val:.4f})')
    ax2.plot([0, 1], [0, 1], color='#94A3B8', linestyle=':', linewidth=1.3, label='Random Baseline')
    ax2.set_xlabel('False Positive Rate / Recall', fontsize=10)
    ax2.set_ylabel('True Positive Rate / Precision', fontsize=10)
    ax2.set_title('Test Link Prediction ROC & PR Curves', fontsize=11, fontweight='bold')
    ax2.legend(loc='lower left')

    # 3. Confusion Matrix Heatmap
    ax3 = axes[1, 0]
    cm_arr = np.array(cm)
    im = ax3.imshow(cm_arr, cmap='Blues')
    ax3.set_xticks([0, 1])
    ax3.set_yticks([0, 1])
    ax3.set_xticklabels(['Pred Negative (0)', 'Pred Positive (1)'])
    ax3.set_yticklabels(['True Negative (0)', 'True Positive (1)'])
    ax3.set_title('Test Link Prediction Confusion Matrix', fontsize=11, fontweight='bold')

    thresh = cm_arr.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm_arr[i, j] / np.sum(cm_arr) * 100.0
            ax3.text(
                j,
                i,
                f"{cm_arr[i, j]:,}\n({pct:.1f}%)",
                ha='center',
                va='center',
                color='white' if cm_arr[i, j] > thresh else '#1E293B',
                fontweight='bold',
                fontsize=10,
            )
    ax3.grid(False)

    # 4. 2D PCA Embedding Space of Movies & Genres
    ax4 = axes[1, 1]
    movie_emb = z_dict['movie'].cpu().numpy()
    genre_emb = z_dict['genre'].cpu().numpy()

    pca = PCA(n_components=2, random_state=42)
    combined = np.vstack([movie_emb, genre_emb])
    proj = pca.fit_transform(combined)
    m_proj = proj[: len(movie_emb)]
    g_proj = proj[len(movie_emb) :]

    # Color movies by primary genre (top 6 common genres)
    top_genres = ['Drama', 'Comedy', 'Action', 'Thriller', 'Documentary', 'Sci-Fi']
    palette = ['#3B82F6', '#10B981', '#EF4444', '#8B5CF6', '#F59E0B', '#06B6D4']
    primary_colors = []
    for m_idx in range(len(movie_emb)):
        m_genres = movie_meta.get(m_idx, {}).get('genres', [])
        assigned = '#CBD5E1'
        for g_name, col in zip(top_genres, palette):
            if g_name in m_genres:
                assigned = col
                break
        primary_colors.append(assigned)

    ax4.scatter(m_proj[:, 0], m_proj[:, 1], c=primary_colors, alpha=0.45, s=16, label='Movies')
    ax4.scatter(g_proj[:, 0], g_proj[:, 1], c='#0F172A', marker='*', s=130, zorder=5, label='Genre Nodes')
    for g_idx, g_name in enumerate(all_genres):
        if g_name in top_genres:
            ax4.annotate(
                g_name,
                (g_proj[g_idx, 0], g_proj[g_idx, 1]),
                xytext=(4, 4),
                textcoords='offset points',
                fontsize=8.5,
                fontweight='bold',
                color='#0F172A',
            )

    ax4.set_title('2D PCA of Learned Heterogeneous Embeddings (Movies & Genres)', fontsize=11, fontweight='bold')
    ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)', fontsize=9.5)
    ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)', fontsize=9.5)
    ax4.legend(loc='upper right', fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved evaluation plots to '{save_path}'.")


def train_and_evaluate_hetero(epochs=45, lr=0.005, hidden_dim=64, weight_decay=1e-4):
    torch.manual_seed(42)
    np.random.seed(42)

    hetero_path = 'movielens_hetero_data.pt'
    if not os.path.exists(hetero_path):
        payload = build_hetero_movielens_graph()
    else:
        payload = torch.load(hetero_path, weights_only=False)

    data = payload['hetero_data']
    n_users = payload['n_users']
    n_movies = payload['n_movies']
    forbidden_keys = payload['forbidden_keys']

    train_pos_edge_index = payload['train_pos_edge_index']
    val_pos_edge_index = payload['val_pos_edge_index']
    val_neg_edge_index = payload['val_neg_edge_index']
    test_pos_edge_index = payload['test_pos_edge_index']
    test_neg_edge_index = payload['test_neg_edge_index']

    node_feature_dims = {ntype: data[ntype].x.shape[1] for ntype in data.node_types}
    num_nodes_dict = {ntype: data[ntype].num_nodes for ntype in data.node_types}

    model = HeteroMovieGNN(
        node_feature_dims=node_feature_dims,
        num_nodes_dict=num_nodes_dict,
        hidden_dim=hidden_dim,
        dropout=0.2,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    history = {
        'epoch': [],
        'train_loss': [],
        'val_roc_auc': [],
        'val_pr_auc': [],
        'val_f1': [],
    }

    best_val_auc = 0.0
    best_weights = None
    start_time = time.time()

    num_train_pos = train_pos_edge_index.shape[1]
    print(f"\n==================== Training HeteroMovieGNN (Link Prediction) ====================")
    print(f"Node Types: {data.node_types} | Edge Types: {len(data.edge_types)} directed relations")
    print(f"Train Pos Links: {num_train_pos} | Val Pos/Neg: {val_pos_edge_index.shape[1]} | Test Pos/Neg: {test_pos_edge_index.shape[1]}")

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        # Dynamic negative sampling per epoch so the GNN generalizes across all non-edges
        train_neg_edge_index = sample_negative_edges(
            n_users, n_movies, num_train_pos, forbidden_keys, seed=42 + epoch
        )

        edge_label_index = torch.cat([train_pos_edge_index, train_neg_edge_index], dim=1)
        edge_labels = torch.cat(
            [
                torch.ones(num_train_pos, dtype=torch.float32),
                torch.zeros(num_train_pos, dtype=torch.float32),
            ]
        )

        logits = model(data.x_dict, data.edge_index_dict, edge_label_index)
        loss = criterion(logits, edge_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        # Validation evaluation
        val_metrics, _, _, _ = evaluate_link_prediction(
            model, data.x_dict, data.edge_index_dict, val_pos_edge_index, val_neg_edge_index
        )
        scheduler.step(val_metrics['ROC_AUC'])

        history['epoch'].append(epoch)
        history['train_loss'].append(float(loss.item()))
        history['val_roc_auc'].append(val_metrics['ROC_AUC'])
        history['val_pr_auc'].append(val_metrics['PR_AUC'])
        history['val_f1'].append(val_metrics['F1'])

        if val_metrics['ROC_AUC'] > best_val_auc:
            best_val_auc = val_metrics['ROC_AUC']
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | Loss: {loss.item():.4f} | "
                f"Val ROC-AUC: {val_metrics['ROC_AUC']:.4f} | Val PR-AUC: {val_metrics['PR_AUC']:.4f} | Val F1: {val_metrics['F1']:.4f}"
            )

    train_time = round(time.time() - start_time, 2)
    print(f"HeteroMovieGNN training completed in {train_time:.2f}s. Best Val ROC-AUC: {best_val_auc:.4f}")

    # Load best checkpoint & evaluate on test set
    model.load_state_dict(best_weights)
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(best_weights, 'checkpoints/hetero_gnn_best.pt')

    test_metrics, test_labels, test_probs, z_dict = evaluate_link_prediction(
        model, data.x_dict, data.edge_index_dict, test_pos_edge_index, test_neg_edge_index
    )
    test_metrics['TrainingTime_sec'] = train_time
    test_metrics['BestValROC_AUC'] = round(best_val_auc, 4)

    print("\n=== HeteroMovieGNN Test Link Prediction Results ===")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")

    # Downsample ROC and PR curve points for compact JSON serialization
    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    step_roc = max(1, len(fpr) // 120)
    prec_c, rec_c, _ = precision_recall_curve(test_labels, test_probs)
    step_pr = max(1, len(prec_c) // 120)

    # Save PCA projection coordinates for interactive Streamlit plots
    movie_emb = z_dict['movie'].cpu().numpy()
    genre_emb = z_dict['genre'].cpu().numpy()
    pca = PCA(n_components=2, random_state=42)
    proj = pca.fit_transform(np.vstack([movie_emb, genre_emb]))

    results_payload = {
        'metrics': test_metrics,
        'history': history,
        'schema': {
            'node_types': {ntype: int(data[ntype].num_nodes) for ntype in data.node_types},
            'node_feature_dims': {ntype: int(data[ntype].x.shape[1]) for ntype in data.node_types},
            'edge_types': {
                f"({src}, {rel}, {dst})": int(data[src, rel, dst].edge_index.shape[1])
                for (src, rel, dst) in data.edge_types
            },
        },
        'curves': {
            'fpr': fpr[::step_roc].tolist() + [float(fpr[-1])],
            'tpr': tpr[::step_roc].tolist() + [float(tpr[-1])],
            'pr_precision': prec_c[::step_pr].tolist(),
            'pr_recall': rec_c[::step_pr].tolist(),
        },
        'pca': {
            'explained_variance': pca.explained_variance_ratio_.tolist(),
            'movie_coords': proj[: len(movie_emb)].tolist(),
            'genre_coords': proj[len(movie_emb) :].tolist(),
        },
    }

    with open('hetero_results.json', 'w') as f:
        json.dump(results_payload, f, indent=2)
    print("Saved 'hetero_results.json'.")

    generate_evaluation_plots(
        history,
        test_labels,
        test_probs,
        test_metrics['ConfusionMatrix'],
        z_dict,
        payload['movie_meta'],
        payload['all_genres'],
    )

    return results_payload


if __name__ == '__main__':
    train_and_evaluate_hetero()
