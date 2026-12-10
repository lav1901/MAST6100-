################################################################################
# MAST6100 - UCI Adult: deep feedforward neural network with keras3
################################################################################

##### R, PYTHON AND PACKAGE VERSIONS ###########################################
# R version: 4.6.2
# keras3: 1.5.1
# Python 3.11, tensorflow 2.18 and numpy >= 2.0 are installed automatically by
# reticulate.

##### SET-UP OF KERAS AND TENSORFLOW ###########################################
Sys.setenv(RETICULATE_PYTHON = "managed")      
# reticulate creates and manages its own Python environment
library(keras3)                                # keras interface to tensorflow
reticulate::py_require("numpy<2", action = "remove")   
# remove the default restriction numpy < 2
reticulate::py_require(c("numpy>=2.0", "tensorflow==2.18.*"),   
                       python_version = "3.11")
# request versions that work together
set.seed(seed_val)                             
# seed for the random steps in R (seed_val = 12)
set_random_seed(seed_val)                      
# seed for tensorflow (initial weights, dropout, batches)

##### INPUT MATRICES AND SCALING ###############################################
# model.matrix() turns the factors into dummy variables
# (-1 removes the intercept).
# Both data sets have the same factor levels, so they get the same columns.
x_train_raw <- model.matrix(income ~ . - 1, data = train_data)
x_test_raw <- model.matrix(income ~ . - 1, data = test_data)
dim(x_train_raw)
dim(x_test_raw)
ncol(x_train_raw) == ncol(x_test_raw)         

# Standardising with the training mean and sd only, and using the same
# centering and scaling for the test set.
train_mean <- apply(x_train_raw, 2, mean)
train_sd <- sapply(1:ncol(x_train_raw), function(j) {
  sqrt(sum((x_train_raw[, j] - train_mean[j])^2) / (nrow(x_train_raw) - 1))
})
sum(train_sd == 0)                             
x_train <- scale(x_train_raw, center = train_mean, scale = train_sd)
x_test  <- scale(x_test_raw,  center = train_mean, scale = train_sd)
max(abs(apply(x_train, 2, mean)))              

# Response: 1 for >50K and 0 for <=50K
y_train <- as.numeric(train_data$income == ">50K")
y_test <- as.numeric(test_data$income == ">50K")
mean(y_train)
mean(y_test)

# Validation_split takes the last 20% of rows, so the rows are shuffled first
set.seed(seed_val)
shuffle <- sample(1:nrow(x_train), nrow(x_train))
x_train <- x_train[shuffle, ]
y_train <- y_train[shuffle]

##### ARCHITECTURE #############################################################
# Two hidden layers (64 and 32 units, relu) with dropout, and one sigmoid
# output unit that gives the probability of >50K. The model is built by a
# function so that exactly the same network is used in the two fits below.
build_model <- function() {
  model <- keras_model_sequential(input_shape = ncol(x_train)) |>
    layer_dense(units = 64, activation = "relu") |>
    layer_dropout(rate = 0.3) |>
    layer_dense(units = 32, activation = "relu") |>
    layer_dropout(rate = 0.2) |>
    layer_dense(units = 1, activation = "sigmoid")
  # Binary cross-entropy is the loss for a 0/1 response
  model |> compile(loss = "binary_crossentropy",
                   optimizer = optimizer_rmsprop(),
                   metrics = c("accuracy"))
  return(model)
}

set_random_seed(seed_val)
model_val <- build_model()
summary(model_val)                             # layers and number of parameters

##### TRAINING WITH A VALIDATION SPLIT (training data only) ####################
# 20% of the training data is held out to monitor the fit; the test set is not 
# used.
history <- model_val |> fit(x_train, y_train, epochs = 60, batch_size = 128,
                            validation_split = 0.2)
plot(history)                         # training vs validation loss and accuracy

# Number of epochs with the smallest validation loss
best_epoch <- which.min(history$metrics$val_loss)
best_epoch

# Final network: the same architecture, fitted on all the training data for
# best_epoch epochs (a new model, so it starts from new weights)
set_random_seed(seed_val)
model_nn <- build_model()
history_final <- model_nn |> fit(x_train, y_train, epochs = best_epoch,
                                 batch_size = 128)

##### TEST SET EVALUATION (the test set is used once, here) ####################
p_nn <- as.numeric(predict(model_nn, x_test))  # predicted probability of >50K
summary(p_nn)
mean((p_nn > 0.5) == y_test)                   # accuracy at 0.5, as a check

m_nn_05 <- class_metrics(p_nn, truth, 0.5, "Neural network")
m_nn_adj <- class_metrics(p_nn, truth, thr_adj, "Neural network")
m_nn_05$cm
m_nn_adj$cm

# All models together (GLM, random forest and SVM are from the previous results)
results_all <- rbind(results, m_nn_05$metrics, m_nn_adj$metrics)
results_all

##### ROC CURVES AND AUC (all four models) #####################################
auc_nn <- auc_value(p_nn, truth)
round(c(GLM = auc_glm, RF = auc_rf, SVM = auc_svm, NN = auc_nn), 4)

rocplot(p_glm, truth, main = "ROC curves on the test data", col = "blue", 
        lwd = 2)
rocplot(p_rf, truth, add = T, col = "red", lwd = 2)
rocplot(svm_score, truth, add = T, col = "darkgreen", lwd = 2)
rocplot(p_nn, truth, add = T, col = "purple", lwd = 2)
abline(0, 1, lty = 2)
legend("bottomright",
       legend = paste0(c("GLM", "Random forest", "SVM", "Neural network"),
                       " (AUC = ", round(c(auc_glm, auc_rf, auc_svm, auc_nn), 
                                         4), ")"),
       col = c("blue", "red", "darkgreen", "purple"), lwd = 2)

##### BOOTSTRAP OF THE TEST ACCURACY: NEURAL NETWORK VERSUS THE OTHERS #########
# Accuracy at the default rule (0.5); same resample for all models (paired)
ok_nn <- as.numeric(ifelse(p_nn > 0.5, ">50K", "<=50K") == truth)
n_test <- nrow(test_data)
set.seed(seed_val)
boot_nn <- matrix(NA, B, 4, dimnames = list(NULL, c("NN", "NN_minus_GLM",
                                                    "NN_minus_RF", 
                                                    "NN_minus_SVM")))
for (b in 1:B) {
  idx <- sample(1:n_test, n_test, replace = TRUE)   # resample the test people
  boot_nn[b, "NN"] <- mean(ok_nn[idx])
  boot_nn[b, "NN_minus_GLM"] <- mean(ok_nn[idx]) - mean(ok_glm[idx])
  boot_nn[b, "NN_minus_RF"] <- mean(ok_nn[idx]) - mean(ok_rf[idx])
  boot_nn[b, "NN_minus_SVM"] <- mean(ok_nn[idx]) - mean(ok_svm[idx])
}
nn_table <- data.frame(
  quantity = c("NN", "NN - GLM", "NN - RF", "NN - SVM"),
  estimate = round(c(mean(ok_nn), mean(ok_nn) - mean(ok_glm),
                     mean(ok_nn) - mean(ok_rf), mean(ok_nn) - mean(ok_svm)), 4),
  se       = round(sapply(1:4, function(j) se_boot(boot_nn[, j])), 4))
nn_table
# A difference smaller than 2 SE is not clear evidence that one model is better.

##### NOTES ON THE RESULTS #####################################################
# The validation loss was smallest after 29 epochs; after that the training
# accuracy kept rising slightly while the validation accuracy stayed flat, so
# the final network was fitted for 29 epochs.
# At the default rule (0.5) the neural network has test accuracy 0.8520: between
# the logistic regression (0.8472) and the SVM (0.8538), and below the random
# forest (0.8612). The difference from the logistic regression (+0.0048) is
# about 2.7 bootstrap SEs, from the random forest (-0.0092) about 5 SEs, and 
# from the SVM (-0.0018) only about 1.2 SEs, so it is not clearly different 
# from the SVM.
# The neural network has the largest AUC (0.9081 against 0.9024, 0.8997 and
# 0.8987), but the differences are small and no standard error was computed.
# With the lower threshold (0.249) it finds the most >50K people (sensitivity
# 0.86) but has the lowest precision (0.56).
# Limitations: one training run (another seed could give slightly different
# numbers), one train/test split, and an architecture (64 and 32 units) that
# was not tuned.