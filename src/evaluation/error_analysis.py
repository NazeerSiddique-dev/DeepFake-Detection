import os

def save_error_analysis(pred_df):
    """
    Saves predictions and error subsets to CSV files.
    """
    os.makedirs('outputs/errors', exist_ok=True)
    
    pred_df['correct'] = (pred_df['true_label'] == pred_df['pred_label'])
    
    # Save all test predictions
    pred_df.to_csv('outputs/errors/test_predictions.csv', index=False)
    
    # False Positives: Real predicted as Fake
    fp_df = pred_df[(pred_df['true_label'] == 0) & (pred_df['pred_label'] == 1)]
    fp_df.to_csv('outputs/errors/false_positives.csv', index=False)
    
    # False Negatives: Fake predicted as Real
    fn_df = pred_df[(pred_df['true_label'] == 1) & (pred_df['pred_label'] == 0)]
    fn_df.to_csv('outputs/errors/false_negatives.csv', index=False)
