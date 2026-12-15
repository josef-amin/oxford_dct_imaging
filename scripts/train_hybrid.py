# '''training a model that uses both train_cnn and train features. 
# the model will run train_cnn and train_features for the same training dataset, and then by object ID can compare the prediction confidence.
# the prediction confidence will be added as a column to the output dataframe for both the original scripts. 
# the more confident picks are then the labels chosen'''


#call on train_cnn using using the loss function weve optimised for 

#call on predict_cnn to loop each df to find the condfidence estimates under the threshold 
    #when one is under the threshold, then call on train_features and find that confidence level 
    #choose the better one and inseert that label into the dataframe 

import subprocess

import pandas as pd

cnn_pred_uvp6net_csv_folder = "outputs/test_confidence_column1412"
features_pred_uvp6net_csv_folder = "outputs/rf"


subprocess.run(
    ["python3", "scripts/train_cnn.py", "--epochs", "10", "--out-dir", cnn_pred_uvp6net_csv_folder],
    check=True,
)
subprocess.run(
    ["python3", "scripts/train_features.py", "--out-dir", features_pred_uvp6net_csv_folder],
    check=True,
)

cnn_pred_uvp6net_csv_filename = cnn_pred_uvp6net_csv_folder + "/predictions_uvp6net_test.csv"
features_pred_uvp6net_csv_filename = features_pred_uvp6net_csv_folder + "/predictions_uvp6net_test.csv"

df1 = pd.read_csv(cnn_pred_uvp6net_csv_filename)
df2 = pd.read_csv(features_pred_uvp6net_csv_filename)

df_combo = pd.DataFrame({"object_id": [], "label": [], "confidence": []})

for i in range(len(df1)):
    if df1["object_id"][i] == df2["object_id"][i]:
        if df1["confidence"][i] >= df2["confidence"][i]:
            df_combo = pd.concat([df_combo, df1.iloc[[i]]], ignore_index=True)
        else:
            df_combo = pd.concat([df_combo, df2.iloc[[i]]], ignore_index=True)

df_combo["object_id"] = df_combo["object_id"].astype(int)

save_loc = "outputs/testing_combo_prediction/predictions_uvp6net_test.csv"
df_combo.to_csv(save_loc, index=False)


# TODO - find a way to score the new combined predictions csv


