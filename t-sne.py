import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import pdb

# parameters
text_file   = './data/text_features.json'
visual_file = './data/visual_features.json'
output_path = './results/tsne_combined.png'
alpha       = 0.3
pca_components   = 50
tsne_perplexity  = 30
tsne_iter        = 1000
dpi              = 300
marker_size      = 10

# load text features
with open(text_file, 'r') as f:
    text_data = json.load(f)
text_feats   = np.array([item['feature'] for item in text_data])
text_labels  = np.array([item['class']   for item in text_data])

# load visual features
with open(visual_file, 'r') as f:
    visual_data = json.load(f)
feat_list  = []
for vid in visual_data:
    frames = np.array(vid['feature'])        # shape: (n_frames, 1024)
    feat_list.append(frames)
vis_feats  = np.vstack(feat_list) 
# vis_feats  = np.array([item['feature'] for item in visual_data])

vis_labels = np.array([item['class']   for item in visual_data])
expanded_labels = []
for label, frames in zip(vis_labels, feat_list):
    expanded_labels.extend([label] * frames.shape[0])
vis_labels = np.array(expanded_labels)


# combine for joint embedding
all_feats  = np.vstack([text_feats, vis_feats])

# PCA 전처리
pca = PCA(n_components=pca_components, random_state=42)
feats_pca = pca.fit_transform(all_feats)

# t-SNE
tsne = TSNE(
    n_components=2,
    perplexity=tsne_perplexity,
    n_iter=tsne_iter,
    init='pca',
    random_state=42,
    metric='cosine'
)
emb = tsne.fit_transform(feats_pca)

# 분할
n_text = text_feats.shape[0]
emb_text = emb[:n_text]
emb_vis  = emb[n_text:]

# 컬러맵 정의
text_colors = {0: 'white', 1: 'green', 2: 'red',    3: 'blue'}
vis_colors  = {0: 'gray',  1: 'yellow',2: 'magenta',3: 'cyan'}

# plot
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('black')
ax.set_facecolor('black')
ax.set_xticks([])
ax.set_yticks([])

# text features
ax.scatter(
    emb_text[:, 0], emb_text[:, 1],
    c=[text_colors[c] for c in text_labels],
    alpha=alpha, s=marker_size, edgecolors='none',
    label='text features'
)
# visual features
ax.scatter(
    emb_vis[:, 0], emb_vis[:, 1],
    c=[vis_colors[c] for c in vis_labels],
    alpha=alpha, s=marker_size, edgecolors='none',
    label='visual features'
)

plt.title('t-SNE Combined (text vs visual)', color='white')
# 범례가 필요하면 주석 해제
# plt.legend(loc='upper right', facecolor='black', framealpha=0.5, labelcolor='white')

# 저장
fig.savefig(
    output_path,
    dpi=dpi,
    facecolor=fig.get_facecolor(),
    bbox_inches='tight'
)
print(f'saved combined t-SNE to {output_path}')