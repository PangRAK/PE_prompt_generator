import json
import numpy as np
import matplotlib.pyplot as plt

# parameters
text_file    = './data/text_features.json'
visual_file  = './data/visual_features.json'
corr_output  = './results/corr_matrix.png'
dpi          = 300
classes      = [0, 1, 2, 3]  # 사용된 클래스 목록

# load text features
with open(text_file, 'r') as f:
    text_data = json.load(f)
text_feats  = np.array([item['feature'] for item in text_data])
text_labels = np.array([item['class']   for item in text_data])

# load visual features
with open(visual_file, 'r') as f:
    visual_data = json.load(f)
feat_list   = []
vis_labels  = []
for vid in visual_data:
    frames = np.array(vid['feature'])        # shape: (n_frames, feature_dim)
    feat_list.append(frames)
    vis_labels.extend([vid['class']] * frames.shape[0])
vis_feats  = np.vstack(feat_list)
vis_labels = np.array(vis_labels)

# 클래스별 평균 벡터 계산
mean_text = []
mean_vis  = []
for c in classes:
    mean_text.append(text_feats[text_labels == c].mean(axis=0))
    mean_vis.append(vis_feats[vis_labels == c].mean(axis=0))
mean_text = np.stack(mean_text)  # shape: (4, feature_dim)
mean_vis  = np.stack(mean_vis)   # shape: (4, feature_dim)

# 상관 계수 행렬 계산 (4 x 4)
corr_mat = np.zeros((len(classes), len(classes)))
for i, mv in enumerate(mean_vis):
    for j, mt in enumerate(mean_text):
        # 두 벡터 간 피어슨 상관 계수
        corr = np.corrcoef(mv, mt)[0,1]
        corr_mat[i, j] = corr

# 히트맵 그리기
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr_mat, vmin=-1, vmax=1, cmap='coolwarm')

# 축 레이블링
ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))
ax.set_xticklabels([f"text {c}" for c in classes])
ax.set_yticklabels([f"vis  {c}" for c in classes])
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

# 컬러바
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel("pearson correlation", rotation=-90, va="bottom")

plt.title('visual vs text feature correlation', pad=12)
plt.tight_layout()

# 저장
fig.savefig(corr_output, dpi=dpi, bbox_inches='tight')
print(f'saved correlation matrix to {corr_output}')
