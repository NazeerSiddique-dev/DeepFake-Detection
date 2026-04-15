import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def compute_metrics(y_true, y_pred_prob, threshold=0.5):
    """
    Computes standard classification metrics.
    """
    y_pred = (y_pred_prob >= threshold).astype(int)
    
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_pred_prob),
        "n_samples": int(len(y_true))
    }
    return metrics

def compute_source_metrics(df, threshold=0.5):
    """
    Computes metrics partitioned by the image source (e.g. real, fake_gan, fake_diffusion).
    Expects df with columns: ['true_label', 'p_fake', 'source']
    """
    source_results = []
    
    for source in df['source'].unique():
        sub_df = df[df['source'] == source]
        if len(sub_df) < 2:
            continue
            
        m = compute_metrics(sub_df['true_label'].values, sub_df['p_fake'].values, threshold)
        m['source'] = source
        source_results.append(m)
        
    return pd.DataFrame(source_results)
