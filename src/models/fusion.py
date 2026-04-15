from tensorflow.keras.layers import Concatenate, Dense, Dropout

def build_fusion_head(features_list, fusion_dim, dropout_rate):
    """
    Builds the fusion head that combines features from multiple branches.
    """
    if len(features_list) > 1:
        x = Concatenate(name="fusion_concat")(features_list)
    else:
        x = features_list[0]
        
    x = Dense(fusion_dim, activation="relu", name="fusion_d1")(x)
    x = Dropout(dropout_rate, name="fusion_drop1")(x)
    
    x = Dense(64, activation="relu", name="fusion_d2")(x)
    x = Dropout(dropout_rate, name="fusion_drop2")(x)
    
    output = Dense(1, activation="sigmoid", name="output")(x)
    return output
