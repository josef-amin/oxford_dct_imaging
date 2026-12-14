'''training a model that uses both train_cnn and train features. 
the model will run train_cnn and train_features for the same training dataset, and then by object ID can compare the prediction confidence.
the prediction confidence will be added as a column to the output dataframe for both the original scripts. 
the more confident picks are then the labels chosen'''


#call on train_cnn using using the loss function weve optimised for 

#call on predict_cnn to loop each df to find the condfidence estimates under the threshold 
    #when one is under the threshold, then call on train_features and find that confidence level 
    #choose the better one and inseert that label into the dataframe 
