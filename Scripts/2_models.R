################################################################################
# MAST6100 - UCI Adult: Models (logistic regression, random forest,
# radial SVM). 
################################################################################

##### R AND PACKAGE VERSIONS ###################################################
# R version: 4.6.2 
# MASS 7.3-66, e1071 1.7-17, ROCR 1.0-12, hnp 1.2-7
# randomForest: 4.7-1.2
# Installing the packages (if not done earlier):
# install.packages("randomForest"); install.packages("hnp")

##### USER DEFINED INPUTS ######################################################
seed_val <- 12          # seed for every random step
B <- 500         # number of bootstrap samples for the test accuracy

##### SET-UP ###################################################################
set.seed(seed_val)
library(MASS)      # stepAIC (this masks dplyr's select, which is not used here)
library(hnp)            # half-normal plots
library(randomForest)   # random forest
library(e1071)          # svm and tune
library(ROCR)           # ROC curves

truth <- test_data$income # true test labels: used only for the final evaluation
# All choices use the training data only.
# Threshold chosen in advance: the training proportion of >50K (about 0.25),
# because the classes are imbalanced (75% / 25%). It is not tuned on the 
# test set.
thr_adj <- mean(train_data$income == ">50K")
thr_adj

##### HELPER FUNCTIONS #########################################################
# Confusion matrix and metrics for a score and a threshold.
# Both levels are forced, so the table is always 2 x 2 and is read by NAME.
class_metrics <- function(score, truth, threshold, model_name) {
  pred <- factor(ifelse(score > threshold, ">50K", "<=50K"),
                 levels = c("<=50K", ">50K"))
  cm <- table(pred = pred, true = truth)
  tp <- cm[">50K", ">50K"]
  fp <- cm[">50K", "<=50K"]
  fn <- cm["<=50K", ">50K"]
  tn <- cm["<=50K", "<=50K"]
  precision <- tp / (tp + fp)
  sensitivity <- tp / (tp + fn)
  out <- data.frame(model = model_name, threshold   = round(threshold, 3),
                    accuracy = round((tp + tn) / (tp + tn + fp + fn), 4),
                    sensitivity = round(sensitivity, 4),
                    specificity = round(tn / (tn + fp), 4),
                    precision = round(precision, 4),
                    F1 = round(2 * precision * sensitivity /
                                          (precision + sensitivity), 4))
  return(list(cm = cm, metrics = out))
}

# AUC = probability that a random >50K person gets a higher score than a
# random <=50K person (ties count 1/2)
auc_value <- function(score, truth) {
  pos_scores <- score[truth == ">50K"]
  neg_scores <- score[truth == "<=50K"]
  mean(sapply(pos_scores, function(s) mean(s > neg_scores) + 
                0.5 * mean(s == neg_scores)))
}

# Standard error of a bootstrap vector
se_boot <- function(x) sqrt(sum((x - mean(x))^2) / (length(x) - 1))

# ROC curve of a score (lecturer's rocplot)
rocplot <- function(pred, truth, ...) {
  predob <- prediction(pred, truth)
  perf <- performance(predob, "tpr", "fpr")
  plot(perf, ...)
}

##### LOGISTIC REGRESSION ######################################################
glm_full <- glm(income ~ ., data = train_data, family = binomial)
summary(glm_full)

# Variable selection by AIC, in both directions 
glm_step <- stepAIC(glm_full, direction = "both")
summary(glm_step)               # final formula, coefficients and AIC (bottom)

# Odds ratios with approximate 95% intervals 
glm_sum <- summary(glm_step)
est <- glm_sum$coefficients[, "Estimate"]
se <- glm_sum$coefficients[, "Std. Error"]
or_table <- data.frame(odds_ratio = round(exp(est), 3),
                       lower = round(exp(est - 2 * se), 3),
                       upper = round(exp(est + 2 * se), 3))
or_table
# Read one effect by its name, for example: or_table["hours_per_week", ]
# capital_gain and capital_loss are per one dollar, so their odds ratios round
# to 1.000. 
# Here they are shown per 1000 dollars (estimate and SE times 1000), by name.
cap_names <- c("capital_gain", "capital_loss")
cap_table <- data.frame(odds_ratio = round(exp(1000 * est[cap_names]), 3),
                        lower = round(exp(1000 * (est[cap_names] - 2 * se[cap_names])), 3),
                        upper = round(exp(1000 * (est[cap_names] + 2 * se[cap_names])), 3))
cap_table
# Residual diagnostics: half-normal plot with simulated envelope
set.seed(seed_val)
hnp(glm_step)

# Test predictions (probabilities)
p_glm <- predict(glm_step, newdata = test_data, type = "response")
summary(p_glm)

##### RANDOM FOREST ############################################################
# m = sqrt(p) predictors tried at each split (p = 12 predictors)
mtry_rf <- round(sqrt(ncol(train_data) - 1))
mtry_rf
set.seed(seed_val)
rf_fit <- randomForest(income ~ ., data = train_data, mtry = mtry_rf, 
                       importance = TRUE)
rf_fit                      # prints the OOB error and the OOB confusion matrix
importance(rf_fit)
varImpPlot(rf_fit)

# Test predictions: probability of >50K
p_rf <- predict(rf_fit, newdata = test_data, type = "prob")[, ">50K"]

##### SUPPORT VECTOR MACHINE (RADIAL) ##########################################
# Standardise the numeric predictors with the training mean and sd only,
# and apply exactly the same centering and scaling to the test set (no leakage).
num_vars <- c("age", "education_num", "capital_gain", "capital_loss", 
              "hours_per_week")
train_mean <- apply(train_data[, num_vars], 2, mean)
train_sd <- sapply(num_vars, function(v) {
  sqrt(sum((train_data[, v] - train_mean[v])^2) / (nrow(train_data) - 1))
})
svm_train <- train_data
svm_test <- test_data
svm_train[, num_vars] <- scale(train_data[, num_vars], 
                               center = train_mean, scale = train_sd)
svm_test[, num_vars] <- scale(test_data[, num_vars], 
                              center = train_mean, scale = train_sd)
# Checking that training means are about 0 and sds about 1
round(apply(svm_train[, num_vars], 2, mean), 3)
round(apply(svm_test[, num_vars], 2, mean), 3)

# Tune cost and gamma by 10-fold CV on a stratified sub-sample of the training
# set (3000 rows with the same share of >50K as the training set)
set.seed(seed_val)
n_tune <- 3000
n_high <- round(n_tune * mean(train_data$income == ">50K"))
idx_low <- (1:nrow(svm_train))[svm_train$income == "<=50K"]
idx_high <- (1:nrow(svm_train))[svm_train$income == ">50K"]
tune_rows <- c(sample(idx_low, n_tune - n_high), sample(idx_high, n_high))
tune_data <- svm_train[tune_rows, ]

tune.out <- tune(svm, income ~ ., data = tune_data, kernel = "radial", 
                 scale = FALSE, ranges = list(cost = c(1, 10, 100), 
                                              gamma = c(0.01, 0.03, 0.1)))
summary(tune.out)
bestmod <- tune.out$best.model
best_cost <- bestmod$cost
best_gamma <- bestmod$gamma
best_cost
best_gamma

# Final SVM on the FULL training set
svm_fit <- svm(income ~ ., data = svm_train, kernel = "radial",
               cost = best_cost, gamma = best_gamma, scale = FALSE,
               decision.values = TRUE)
summary(svm_fit)

# Test scores = decision values. A larger score should mean ">50K". The sign
# depends on the level order, so it is checked with the predicted classes.
svm_obj <- predict(svm_fit, newdata = svm_test, decision.values = TRUE)
svm_dec <- as.numeric(attributes(svm_obj)$decision.values)
svm_score <- svm_dec
if (mean(svm_dec[svm_obj == ">50K"]) < mean(svm_dec[svm_obj == "<=50K"])) {
  svm_score <- -svm_dec
}
# Checking that this is 0, because the SVM rule is "score > 0"
sum((svm_score > 0) != (svm_obj == ">50K"))

##### TEST SET EVALUATION (the test set is used once, here) ####################
# Baseline: always predict "<=50K"
mean(truth == "<=50K")

m_glm_05 <- class_metrics(p_glm, truth, 0.5,     "GLM stepAIC")
m_glm_adj <- class_metrics(p_glm, truth, thr_adj, "GLM stepAIC")
m_rf_05 <- class_metrics(p_rf,  truth, 0.5,     "Random forest")
m_rf_adj <- class_metrics(p_rf,  truth, thr_adj, "Random forest")
m_svm <- class_metrics(svm_score, truth, 0,   "SVM radial")
# SVM scores are not probabilities, so only its own rule (score > 0) is used

m_glm_05$cm
m_glm_adj$cm
m_rf_05$cm
m_rf_adj$cm
m_svm$cm

results <- rbind(m_glm_05$metrics, m_glm_adj$metrics, m_rf_05$metrics,
                 m_rf_adj$metrics, m_svm$metrics)
results

##### ROC CURVES AND AUC (all three models) ####################################
auc_glm <- auc_value(p_glm, truth)
auc_rf <- auc_value(p_rf, truth)
auc_svm <- auc_value(svm_score, truth)
round(c(GLM = auc_glm, RF = auc_rf, SVM = auc_svm), 4)

rocplot(p_glm, truth, main = "ROC curves on the test data", col ="blue",lwd = 2)
rocplot(p_rf, truth, add = T, col = "red", lwd = 2)
rocplot(svm_score, truth, add = T, col = "darkgreen", lwd = 2)
abline(0, 1, lty = 2)
legend("bottomright",
       legend = paste0(c("GLM", "Random forest", "SVM"), " (AUC = ",
                       round(c(auc_glm, auc_rf, auc_svm), 4), ")"),
       col = c("blue", "red", "darkgreen"), lwd = 2)

##### BOOTSTRAP OF THE TEST ACCURACY ###########################################
# Accuracy at the default rule (0.5, and score > 0 for the SVM)
ok_glm <- as.numeric(ifelse(p_glm > 0.5, ">50K", "<=50K") == truth)
ok_rf <- as.numeric(ifelse(p_rf > 0.5, ">50K", "<=50K") == truth)
ok_svm <- as.numeric(ifelse(svm_score > 0, ">50K", "<=50K") == truth)

n_test <- nrow(test_data)
set.seed(seed_val)
boot_acc <- matrix(NA, B, 3, dimnames = list(NULL, c("GLM", "RF", "SVM")))
for (b in 1:B) {
  idx <- sample(1:n_test, n_test, replace = TRUE)   # resample the test people
  boot_acc[b, "GLM"] <- mean(ok_glm[idx])
  boot_acc[b, "RF"] <- mean(ok_rf[idx])
  boot_acc[b, "SVM"] <- mean(ok_svm[idx])
}
# Same resample for all models, so the differences are paired
boot_diff <- cbind(RF_minus_GLM = boot_acc[, "RF"] - boot_acc[, "GLM"],
                   SVM_minus_GLM = boot_acc[, "SVM"] - boot_acc[, "GLM"],
                   SVM_minus_RF = boot_acc[, "SVM"] - boot_acc[, "RF"])
boot_table <- data.frame(
  quantity = c("GLM", "RF", "SVM", "RF - GLM", "SVM - GLM", "SVM - RF"),
  estimate = round(c(mean(ok_glm), mean(ok_rf), mean(ok_svm),
                     mean(ok_rf) - mean(ok_glm), mean(ok_svm) - mean(ok_glm),
                     mean(ok_svm) - mean(ok_rf)), 4), 
  se = round(c(se_boot(boot_acc[, "GLM"]), se_boot(boot_acc[, "RF"]),
               se_boot(boot_acc[, "SVM"]), se_boot(boot_diff[, 
               "RF_minus_GLM"]), se_boot(boot_diff[, "SVM_minus_GLM"]),
               se_boot(boot_diff[, "SVM_minus_RF"])), 4))
boot_table

##### NOTES ON THE RESULTS #####################################################
# All three models beat the baseline accuracy of 0.7543 (always "<=50K").
# At the default rule the random forest has the highest accuracy, then the SVM,
# and the logistic regression; the differences are small (at most 1.4
# percentage points) but larger than 2 bootstrap SEs, so they are probably not
# due to sampling variation in the test set alone.
# The AUCs are almost equal (0.902, 0.900 and 0.899), so the models rank
# people about equally well; accuracy differences mostly reflect where each
# model's cut-off sits.
# At the default rule all models find only about 60-64% of the >50K people.
# The lower threshold (0.249) finds more of them (sensitivity 0.84 for the
# logistic regression, 0.79 for the random forest) but lowers accuracy and
# precision, so the choice depends on which error matters more.
# Limitations: one fixed train/test split; the bootstrap only resamples the
# test set (it does not include the variability from fitting the models);
# complete cases only; the SVM was tuned on a 3000-row subsample.