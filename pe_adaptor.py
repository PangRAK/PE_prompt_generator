import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from sklearn.metrics import calinski_harabasz_score
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import open_clip
import numpy as np
from tqdm import tqdm
import json
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from mpl_toolkits.mplot3d import Axes3D
import pdb

# ==============================================================================
# Part 1: Helper Functions (Common)
# ==============================================================================

class AdaptationMLP(nn.Module):
    # (이전과 동일한 MLP 모델 코드)
    def __init__(self, image_feature_dim, text_feature_dim, hidden_dim=512):
        super().__init__()
        input_dim = image_feature_dim + text_feature_dim
        self.mlp_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, image_features, text_features, return_hidden=False):
        combined_features = torch.cat([image_features, text_features], dim=1)
        hidden_output = self.mlp_layers(combined_features)
        logits = self.output_layer(hidden_output)
        
        if return_hidden:
            return logits, hidden_output
        return logits

def calculate_separation_metrics(features, labels, num_samples_for_metric=10000):
    # Normalize features for fair distance comparison
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    if len(features) > num_samples_for_metric:
        indices = np.random.choice(np.arange(len(features)), num_samples_for_metric, replace=False)
        features_sample, labels_sample = features[indices], labels[indices]
    else:
        features_sample, labels_sample = features, labels

    metrics = {}
    print(f"Calculating CH score for {len(features_sample)} samples...")
    metrics['variance_ratio'] = calinski_harabasz_score(features_sample, labels_sample)
    return metrics

def calculate_intra_class_variance(features, labels):
    # Normalize features for fair distance comparison
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    unique_labels = np.unique(labels)
    total_intra_class_dist = 0
    num_classes_with_samples = 0
    for label in unique_labels:
        class_features = features[labels == label]
        if len(class_features) > 1:
            centroid = np.mean(class_features, axis=0)
            dist = np.mean(np.linalg.norm(class_features - centroid, axis=1))
            total_intra_class_dist += dist
            num_classes_with_samples += 1
    return total_intra_class_dist / num_classes_with_samples if num_classes_with_samples > 0 else 0

# ==============================================================================
# Part 2A: MLP Adaptation Pipeline
# (이전 코드와 거의 동일, 함수 호출 구조만 일부 변경)
# ==============================================================================

def run_mlp_pipeline(config, common_params):
    # (이전과 동일한 MLP 파이프라인 코드)
    case_name = f"mlp_proj_{'on' if config['use_proj'] else 'off'}_norm_{'on' if config['normalize'] else 'off'}"
    print("\n" + "#"*80)
    print(f"### RUNNING CASE: {case_name}")
    print("#"*80)

    device = common_params['device']
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='openai')
    model = model.to(device)

    if not config['use_proj']:
        model.visual.proj = None
        model.text_projection = None
    
    image_dim = 512 if config['use_proj'] else 768
    text_dim = 512
    mlp_model = AdaptationMLP(image_dim, text_dim).to(device)
    
    train_dataset = ImageFolder(common_params['train_dir'], transform=preprocess)
    num_classes = len(train_dataset.classes)
    with open(os.path.join(common_params['data_dir'], 'ImageNet_class_index.json'), 'r') as f:
        idx_to_label = {int(k): v for k, v in json.load(f).items()}
    text_prompts = [f"a photo of a {idx_to_label[i][1].replace('_', ' ')}" for i in range(num_classes)]
    text_tokens = open_clip.tokenize(text_prompts).to(device)

    # --- Consistent t-SNE class selection and color mapping across epochs/models ---
    from torchvision.datasets import ImageFolder as _IF
    final_test_dataset = _IF(common_params['final_test_dir'], transform=preprocess)
    all_full_labels = np.array([label for _, label in final_test_dataset.samples])
    unique_labels_full = np.unique(all_full_labels)
    if len(unique_labels_full) > 20:
        np.random.seed(42)
        selected_classes = np.random.choice(unique_labels_full, 20, replace=False)
    else:
        selected_classes = unique_labels_full
    # Map class label to color index
    class_to_idx = {cls: idx for idx, cls in enumerate(selected_classes)}
    # Human-readable class names for legend/text
    class_names_selected = [idx_to_label[int(cls)][1].replace('_', ' ') for cls in selected_classes]

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(mlp_model.parameters(), lr=common_params['lr'], weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=2
    )
    best_val_acc, best_model_state = 0.0, None
    
    model.eval()
    # Prepare output directory for t-SNE plots
    output_dir = os.path.join(common_params['output_dir'], 'tsne_epochs_multi')
    os.makedirs(output_dir, exist_ok=True)
    for epoch in range(common_params['epochs']):
        mlp_model.train()
        train_loader = DataLoader(train_dataset, batch_size=common_params['batch_size'], shuffle=True, num_workers=8, pin_memory=True)
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{common_params['epochs']} [Training MLP]"):
            # ... (MLP 훈련 로직, 이전과 동일) ...
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                image_feats = model.encode_image(images, normalize=config['normalize'])
                positive_text_feats = model.encode_text(text_tokens[labels], normalize=config['normalize'])
            
            pdb.set_trace()
            # --- In-batch Negative를 위한 매칭 행렬 구성 ---
            B = image_feats.size(0)
            # Expand image and text to (B, B, D)
            image_feats_expanded = image_feats.unsqueeze(1).expand(-1, B, -1)
            text_feats_expanded = positive_text_feats.unsqueeze(0).expand(B, -1, -1)
            # Flatten to (B*B, D_img) and (B*B, D_txt)
            img_input = image_feats_expanded.reshape(B * B, -1)
            txt_input = text_feats_expanded.reshape(B * B, -1)
            # Compute logits for all pairs
            logits_flat = mlp_model(img_input, txt_input)  # (B*B, 1)
            logits = logits_flat.view(B, B)                # (B, B)
            # CrossEntropy loss: correct pairs are on diagonal
            ground_truth = torch.arange(B, device=device)
            loss = criterion(logits, ground_truth)
            loss.backward()
            optimizer.step()

        val_dataset = ImageFolder(common_params['epoch_val_dir'], transform=preprocess)
        val_loader = DataLoader(val_dataset, batch_size=common_params['batch_size'], shuffle=False, num_workers=16)
        val_acc, _, _, _, _ = run_final_evaluation(model, mlp_model, text_tokens, val_loader, config, device, is_mlp=True, text_batch_size=common_params['text_batch_size'], desc="Validation")
        scheduler.step(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = mlp_model.state_dict().copy()
            print(f"Epoch {epoch+1}: New best validation accuracy: {best_val_acc:.2f}%")

        # --- t-SNE visualization at specific epochs ---
        if (epoch + 1) in [1, 10, 20, 30, 40, 50]:
            # Evaluate on final_test_dataset to get hidden_feats and labels
            final_test_dataset = ImageFolder(common_params['final_test_dir'], transform=preprocess)
            final_loader = DataLoader(final_test_dataset, batch_size=common_params['batch_size'], shuffle=False, num_workers=8)
            _, hidden_feats, labels, _, _ = run_final_evaluation(
                model, mlp_model, text_tokens, final_loader, config, device, is_mlp=True, text_batch_size=common_params['text_batch_size'], desc=f"t-SNE Eval Epoch {epoch+1}"
            )
            # Sample up to 50 samples per selected class for consistent t-SNE
            labels_array = labels
            sampled_indices = []
            for lab in selected_classes:
                lab_idx = np.where(labels_array == lab)[0]
                if len(lab_idx) > 50:
                    sampled = np.random.choice(lab_idx, 50, replace=False)
                else:
                    sampled = lab_idx
                sampled_indices.extend(sampled)
            sampled_indices = np.array(sampled_indices)
            features_for_tsne = hidden_feats[sampled_indices]
            labels_for_tsne = labels_array[sampled_indices]
            # Map labels to color indices
            label_indices = np.array([class_to_idx[int(l)] for l in labels_for_tsne])
            # Compute 3D t-SNE
            tsne = TSNE(n_components=3, perplexity=30, n_iter=1000, random_state=42, n_jobs=-1)
            features_3d = tsne.fit_transform(features_for_tsne)
            # Plot and save
            fig = plt.figure(figsize=(12, 10))
            ax = fig.add_subplot(111, projection='3d')
            sc = ax.scatter(
                features_3d[:, 0], features_3d[:, 1], features_3d[:, 2],
                c=label_indices,
                cmap=plt.cm.get_cmap('tab20', len(selected_classes)),
                alpha=0.7
            )
            # Add class names list on the right
            class_text = '\n'.join(class_names_selected)
            fig.text(0.82, 0.5, class_text, va='center', ha='left', fontsize=9)
            ax.set_title(f"t-SNE 3D of Features (Epoch {epoch+1} - {case_name})", fontsize=16)
            output_path = os.path.join(output_dir, f"tsne_epoch{epoch+1}_{case_name}.png")
            fig.savefig(output_path)
            plt.close(fig)
            print(f"3D t-SNE plot saved to {output_path}")

    if best_model_state:
        mlp_model.load_state_dict(best_model_state)

    print(f"\n--- Final Evaluation and Data Collection for {case_name} ---")
    final_test_dataset = ImageFolder(common_params['final_test_dir'], transform=preprocess)
    final_loader = DataLoader(final_test_dataset, batch_size=common_params['batch_size'], shuffle=False, num_workers=8)
    
    acc, hidden_feats, labels, preds, filepaths = run_final_evaluation(model, mlp_model, text_tokens, final_loader, config, device, is_mlp=True, text_batch_size=common_params['text_batch_size'])
    
    separation_metrics = calculate_separation_metrics(hidden_feats, labels, common_params['samples_for_metrics'])
    
    summary = {
        'case': case_name, 'type': 'MLP', 'proj': config['use_proj'],
        'accuracy': acc, 'variance_ratio (CH)': separation_metrics['variance_ratio'],
    }
    raw_data = {'hidden_feats': hidden_feats, 'labels': labels, 'predictions': preds, 'filepaths': filepaths}
    return {'summary': summary, 'raw_data': raw_data}


def run_final_evaluation(model, mlp_or_clf, text_tokens, loader, config, device, is_mlp=True, text_batch_size=1024, desc="Final Evaluation"):
    if is_mlp:
        model.eval(), mlp_or_clf.eval()
    else:
        model.eval()  # clf는 sklearn 모델

    all_hidden_feats, all_labels, all_preds, all_filepaths = [], [], [], []
    correct, total = 0, 0
    
    # MLP의 경우에만 모든 텍스트 피처를 미리 GPU에 로드
    all_text_feats = None
    if is_mlp and text_tokens is not None:
        with torch.no_grad():
            all_text_feats = model.encode_text(text_tokens, normalize=config['normalize']).to(device)

    for i, (images, labels) in enumerate(tqdm(loader, desc=f"{desc} & Data Collection")):
        images_dev = images.to(device)
        
        # 1. 이미지 피처 추출
        with torch.no_grad():
            image_feats = model.encode_image(images_dev, normalize=config['normalize']) if is_mlp else model.visual(images_dev)
        
        # 2. 예측값 계산
        if is_mlp:
            mlp_model = mlp_or_clf
            batch_scores = []
            with torch.no_grad():
                # --- OOM 방지를 위한 핵심 로직 ---
                # 모든 텍스트 피처를 text_batch_size 만큼의 덩어리로 나누어 처리
                for j in range(0, len(text_tokens), text_batch_size):
                    text_chunk = all_text_feats[j:j+text_batch_size]
                    
                    # 현재 이미지 배치와 텍스트 덩어리의 조합을 만듦
                    img_input = image_feats.unsqueeze(1).expand(-1, len(text_chunk), -1).reshape(-1, image_feats.shape[-1])
                    text_input = text_chunk.unsqueeze(0).expand(len(images), -1, -1).reshape(-1, text_chunk.shape[-1])
                    
                    # 덩어리에 대한 점수 계산
                    chunk_logits = mlp_model(img_input, text_input)
                    batch_scores.append(chunk_logits.view(len(images), -1))

                # 모든 덩어리의 점수를 합쳐 최종 점수 텐서를 만듦
                scores = torch.cat(batch_scores, dim=1)
                preds = scores.argmax(dim=1).cpu()

                # 3. Hidden Features 추출 (정답 쌍에 대해서만, 이 부분은 메모리 부담이 적음)
                correct_text_feats = all_text_feats[labels.to(device)]
                _, hidden_feats = mlp_model(image_feats, correct_text_feats, return_hidden=True)
        else:  # Linear Probe
            clf = mlp_or_clf
            preds = torch.from_numpy(clf.predict(image_feats.cpu().numpy()))
            hidden_feats = image_feats  # 원본 이미지 피처를 hidden_feats로 사용
        
        correct += (preds == labels).sum().item()
        total += len(labels)
        
        # 4. 데이터 저장
        all_hidden_feats.append(hidden_feats.cpu().numpy())
        all_labels.append(labels.numpy())
        all_preds.append(preds.numpy())
        start_idx = i * loader.batch_size
        all_filepaths.extend([s[0] for s in loader.dataset.samples[start_idx:start_idx + len(images)]])

    accuracy = (correct / total) * 100
    print(f"Accuracy ({desc}): {accuracy:.2f}%")

    return accuracy, np.concatenate(all_hidden_feats), np.concatenate(all_labels), np.concatenate(all_preds), all_filepaths


# ==============================================================================
# Part 2B: Linear Probe Pipeline
# ==============================================================================

def save_features(features, labels, path_prefix):
    np.save(f"{path_prefix}_features.npy", features)
    np.save(f"{path_prefix}_labels.npy", labels)

def load_features(path_prefix):
    features = np.load(f"{path_prefix}_features.npy")
    labels = np.load(f"{path_prefix}_labels.npy")
    return features, labels

def train_linear_probe(model, preprocess, train_dir, val_hyp_dir, device, batch_size, num_workers):
    feature_cache_prefix_train = "./results/adaptor/cache_few_768/train"
    os.makedirs(os.path.dirname(feature_cache_prefix_train), exist_ok=True)
    if os.path.exists(f"{feature_cache_prefix_train}_features.npy"):
        X_train, y_train = load_features(feature_cache_prefix_train)
    else:
        print("Extracting train features for Linear Probe...")
        train_dataset = ImageFolder(train_dir, transform=preprocess)
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        features, labels_list = [], []
        with torch.no_grad():
            for images, labels in tqdm(loader):
                # Linear Probe는 관례적으로 LayerNorm 전의 피처를 사용하기도 함.
                # 원본 코드 존중: model.visual 사용
                feats = model.visual(images.to(device))
                features.append(feats.cpu().numpy())
                labels_list.append(labels.numpy())
        X_train, y_train = np.concatenate(features), np.concatenate(labels_list)
        save_features(X_train, y_train, feature_cache_prefix_train)

    feature_cache_prefix_val = "./results/adaptor/fewshot_val"
    os.makedirs(os.path.dirname(feature_cache_prefix_val), exist_ok=True)
    if os.path.exists(f"{feature_cache_prefix_val}_features.npy"):
        X_val_hyp, y_val_hyp = load_features(feature_cache_prefix_val)
    else:
        print("Extracting few-shot val features for Linear Probe...")
        val_dataset = ImageFolder(val_hyp_dir, transform=preprocess)
        loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        features, labels_list = [], []
        with torch.no_grad():
            for images, labels in tqdm(loader):
                feats = model.visual(images.to(device))
                features.append(feats.cpu().numpy())
                labels_list.append(labels.numpy())
        X_val_hyp, y_val_hyp = np.concatenate(features), np.concatenate(labels_list)
        save_features(X_val_hyp, y_val_hyp, feature_cache_prefix_val)
    
    # Original lambda-search logic commented out:
    # print("Finding best lambda for Logistic Regression...")
    # initial_lambdas = [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
    # best_lambda, best_acc = None, -1.0
    # lambda_candidates = sorted(initial_lambdas)
    # for _ in range(5):
    #     scores = [(LogisticRegression(max_iter=1000, C=1.0/lam, solver="lbfgs")
    #                .fit(X_train, y_train).score(X_val_hyp, y_val_hyp), lam)
    #               for lam in lambda_candidates]
    #     scores.sort(reverse=True)
    #     current_best_acc, current_best_lambda = scores[0]
    #     if current_best_acc > best_acc:
    #         best_acc, best_lambda = current_best_acc, current_best_lambda
    #     mid_idx = lambda_candidates.index(current_best_lambda)
    #     if mid_idx == 0 or mid_idx == len(lambda_candidates) - 1: break
    #     lambda_candidates = np.logspace(
    #         np.log10(lambda_candidates[mid_idx-1]),
    #         np.log10(lambda_candidates[mid_idx+1]),
    #         9).tolist()
    #
    # print(f"Best λ: {best_lambda:.2e} with validation acc: {best_acc*100:.2f}%")
    # final_clf = LogisticRegression(max_iter=1000, C=1.0/best_lambda, solver="lbfgs")
    # final_clf.fit(X_train, y_train)
    # return final_clf
    # Fixed lambda to 50.5 instead of searching
    fixed_lambda = 50.5
    print(f"Using fixed λ: {fixed_lambda}")
    final_clf = LogisticRegression(max_iter=1000, C=1.0/fixed_lambda, solver="lbfgs")
    final_clf.fit(X_train, y_train)
    return final_clf

def run_linear_probe_pipeline(config, common_params):
    case_name = "linear_probe_proj_off" # Linear probe는 proj_off만 의미가 있음
    print("\n" + "#"*80)
    print(f"### RUNNING CASE: {case_name}")
    print("#"*80)

    device = common_params['device']
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='openai')
    model.visual.proj = None # Proj layer 제거 (768-dim)
    model = model.to(device).eval()

    clf = train_linear_probe(model, preprocess, common_params['train_dir'], common_params['epoch_val_dir'], 
                             device, common_params['batch_size'], num_workers=8)
    
    print(f"\n--- Final Evaluation and Data Collection for {case_name} ---")
    final_test_dataset = ImageFolder(common_params['final_test_dir'], transform=preprocess)
    final_loader = DataLoader(final_test_dataset, batch_size=common_params['batch_size'], shuffle=False, num_workers=8)

    acc, image_features, labels, preds, filepaths = run_final_evaluation(model, clf, None, final_loader, config, device, is_mlp=False)
    
    # Linear Probe의 경우, 원본 이미지 피처의 분리도를 측정
    separation_metrics = calculate_separation_metrics(image_features, labels, common_params['samples_for_metrics'])

    summary = {
        'case': case_name, 'type': 'Linear Probe', 'proj': False,
        'accuracy': acc, 'variance_ratio (CH)': separation_metrics['variance_ratio'],
    }
    # raw_data의 'hidden_feats'는 원본 이미지 피처가 됨
    raw_data = {'hidden_feats': image_features, 'labels': labels, 'predictions': preds, 'filepaths': filepaths}
    return {'summary': summary, 'raw_data': raw_data}

# ==============================================================================
# Part 3: Analysis Functions
# (이전과 동일한 분석 코드)
# ==============================================================================

def plot_tsne(analysis_data, output_dir, num_samples=2000, class_names=None):
    print("\n--- Plotting t-SNE ---")
    # Select the same classes for all cases
    # Combine labels from all cases to ensure consistency
    all_labels = np.concatenate([data['labels'] for data in analysis_data.values()])
    unique_labels = np.unique(all_labels)
    if len(unique_labels) > 20:
        selected_classes = np.random.choice(unique_labels, 20, replace=False)
    else:
        selected_classes = unique_labels
    print(f"Selected classes for all t-SNE plots: {selected_classes}")
    for case_name, data in analysis_data.items():
        print(f"Processing {case_name}...")
        # 'hidden_feats'는 MLP의 경우 MLP의 hidden layer 출력, Linear Probe의 경우 원본 이미지 피처
        features, labels = data['hidden_feats'], data['labels']

        # Sample up to 50 samples per selected class
        sampled_indices = []
        for lab in selected_classes:
            lab_idx = np.where(labels == lab)[0]
            if len(lab_idx) <= 50:
                sampled = lab_idx
            else:
                sampled = np.random.choice(lab_idx, 50, replace=False)
            sampled_indices.extend(sampled)
        sampled_indices = np.array(sampled_indices)
        features, labels = features[sampled_indices], labels[sampled_indices]
        tsne = TSNE(n_components=3, perplexity=30, n_iter=1000, random_state=42, n_jobs=-1)
        features_3d = tsne.fit_transform(features)

        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        # Scatter points
        sc = ax.scatter(
            features_3d[:, 0], features_3d[:, 1], features_3d[:, 2],
            c=labels,
            cmap=plt.cm.get_cmap('tab20', len(selected_classes)),
            alpha=0.7
        )
        # Adjust layout to make space for class list on the right
        fig.subplots_adjust(right=0.8)
        # List class names on the right margin
        if class_names is not None:
            class_list = [class_names[lab] for lab in selected_classes]
            class_text = '\n'.join(class_list)
            fig.text(0.82, 0.5, class_text, va='center', ha='left', fontsize=9)
        ax.set_title(f"t-SNE 3D of Features ({case_name})", fontsize=16)
        output_path = os.path.join(output_dir, f"tsne3d_{case_name}.png")
        fig.savefig(output_path)
        plt.close(fig)
        print(f"3D t-SNE plot saved to {output_path}")

def analyze_misclassifications(analysis_data, class_names, output_dir, compare_cases):
    print("\n--- Analyzing Misclassifications ---")
    
    case1_name, case2_name = compare_cases
    if case1_name not in analysis_data or case2_name not in analysis_data:
        print(f"Could not find one of the cases for comparison: {case1_name}, {case2_name}. Skipping.")
        return

    data1 = analysis_data[case1_name]
    data2 = analysis_data[case2_name]
    
    case1_correct_case2_wrong, case2_correct_case1_wrong = [], []

    for i in range(len(data1['labels'])):
        label, path = data1['labels'][i], data1['filepaths'][i]
        is_case1_correct = (data1['predictions'][i] == label)
        is_case2_correct = (data2['predictions'][i] == label)

        if is_case1_correct and not is_case2_correct:
            case1_correct_case2_wrong.append(f"File: {path}\n  - True: {class_names[label]}\n  - {case1_name} Pred: {class_names[data1['predictions'][i]]} (Correct)\n  - {case2_name} Pred: {class_names[data2['predictions'][i]]} (Wrong)\n")
        elif not is_case1_correct and is_case2_correct:
            case2_correct_case1_wrong.append(f"File: {path}\n  - True: {class_names[label]}\n  - {case1_name} Pred: {class_names[data1['predictions'][i]]} (Wrong)\n  - {case2_name} Pred: {class_names[data2['predictions'][i]]} (Correct)\n")

    print(f"Comparing: '{case1_name}' vs '{case2_name}'")
    print(f"  - Total images where ONLY '{case1_name}' was correct: {len(case1_correct_case2_wrong)}")
    print(f"  - Total images where ONLY '{case2_name}' was correct: {len(case2_correct_case1_wrong)}")
    
    with open(os.path.join(output_dir, f"misclass_{case1_name}_correct.txt"), "w") as f:
        f.writelines(case1_correct_case2_wrong)
    with open(os.path.join(output_dir, f"misclass_{case2_name}_correct.txt"), "w") as f:
        f.writelines(case2_correct_case1_wrong)
    print(f"Misclassification analysis saved in '{output_dir}'")

# ==============================================================================
# Part 4: Main Execution
# ==============================================================================

def main():
    common_params = {
        'data_dir': '/workspace/jimin/retrieval/data',
        'train_dir': '/workspace/jimin/retrieval/data/few_shot/train_16', 
        'epoch_val_dir': '/workspace/jimin/retrieval/data/few_shot/val_16',
        'final_test_dir': '/workspace/jimin/retrieval/data/val',
        'output_dir': "./results/adaptor",
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'epochs': 50, 'lr': 1e-3, 'batch_size': 128,
        'text_batch_size': 1024,  
        'samples_for_metrics': 10000,
    }

    output_dir = "./results/adaptor"
    os.makedirs(output_dir, exist_ok=True)
    
    experiment_configs = [
        # {'type': 'mlp', 'use_proj': True,  'normalize': False},
        {'type': 'mlp', 'use_proj': False, 'normalize': False},
        {'type': 'linear_probe', 'use_proj': False, 'normalize': False}, # Linear Probe는 proj=False가 표준
    ]
    
    results_summary = []
    analysis_data = {}
    
    for config in experiment_configs:
        if config['type'] == 'mlp':
            pipeline_result = run_mlp_pipeline(config, common_params)
        elif config['type'] == 'linear_probe':
            pipeline_result = run_linear_probe_pipeline(config, common_params)
        else:
            continue

        summary = pipeline_result['summary']
        raw_data = pipeline_result['raw_data']
        
        # 'hidden_feats'는 MLP의 경우 hidden layer 출력, Linear Probe는 원본 이미지 피처
        intra_variance = calculate_intra_class_variance(raw_data['hidden_feats'], raw_data['labels'])
        summary['intra_class_dist'] = intra_variance

        results_summary.append(summary)
        analysis_data[summary['case']] = raw_data

    print("\n\n" + "="*80)
    print("### FINAL COMPREHENSIVE RESULTS (SUMMARY)")
    print("="*80)
    
    df = pd.DataFrame(results_summary)
    print(df.to_string(index=False))
    
    print("\n\n" + "="*80)
    print("### RUNNING ADDITIONAL ANALYSIS")
    print("="*80)
    
    class_names = ImageFolder(common_params['final_test_dir']).classes
    plot_tsne(analysis_data, output_dir, num_samples=2000, class_names=class_names)
    
    # # Proj ON vs Proj OFF 비교
    # analyze_misclassifications(analysis_data, class_names, output_dir,
    #                            compare_cases=('mlp_proj_off_norm_False', 'mlp_proj_on_norm_False'))
    # Proj OFF vs Linear Probe 비교 (가장 공정한 비교)
    analyze_misclassifications(analysis_data, class_names, output_dir,
                               compare_cases=('mlp_proj_off_norm_False', 'linear_probe_proj_off'))
    
    print(f"\nAnalysis Complete. All artifacts saved in '{output_dir}' directory.")

if __name__ == '__main__':
    main()