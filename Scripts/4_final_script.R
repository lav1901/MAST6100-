################################################################################
# MAST6100 - UCI Adult: predicting whether a person earns more than 50K a year.
# The code cleans & explores the data, and fits a logistic regression, a random
# forest, a radial SVM and a neural network, which are compared on the test set.
################################################################################

##### R AND PACKAGE VERSIONS ###################################################
# R version: 4.6.2
# dplyr 1.2.1, ggplot2 4.0.3, MASS 7.3-66, hnp 1.2-7, randomForest 4.7-1.2,
# e1071 1.7-17, ROCR 1.0-12, keras3 1.5.1
# Python 3.11, tensorflow 2.18 and numpy >= 2.0 are installed automatically by
# reticulate. 
# Installing the packages (if not done earlier):
# install.packages(c("dplyr", "ggplot2", "MASS", "hnp", "randomForest",
#                    "e1071", "ROCR", "keras3"))

##### USER DEFINED INPUTS ######################################################
seed_val <- 12                # seed for every random step
collapse_country <- TRUE      # FALSE keeps all 41 countries instead of US / Other
B <- 500                      # number of bootstrap samples for the test accuracy

##### SET-UP ###################################################################
library(dplyr)
library(ggplot2)
set.seed(seed_val)

##### LOAD THE DATA ############################################################
col_names <- c("age", "workclass", "fnlwgt", "education", "education_num",
               "marital_status", "occupation", "relationship", "race", "sex",
               "capital_gain", "capital_loss", "hours_per_week",
               "native_country", "income")

# The working directory must be set to the folder that contains "Data", in 
# which we need adult.data and adult.test. In RStudio: Session > Set
# Working Directory

# adult.data: no header and missing values are coded " ?"
train_raw <- read.csv("Data/adult.data", header = FALSE, na.strings = " ?")
names(train_raw) <- col_names

# adult.test: line 1 is a comment row ("|1x3 Cross validator"), so we read
# everything, drop row 1 and convert age back to numeric
test_raw <- read.csv("Data/adult.test", header = FALSE, na.strings = " ?")
names(test_raw) <- col_names
test_raw <- test_raw[-1, ]
test_raw$age <- as.numeric(test_raw$age)

dim(train_raw)      
dim(test_raw)       
head(train_raw)
# Duplicate check: paste the 15 columns of each row into one text string.
# Rows with the same string are exact duplicates.
key_train <- apply(train_raw, 1, paste, collapse = "_")
key_test  <- apply(test_raw, 1, paste, collapse = "_")
nrow(train_raw) - length(table(key_train))  
# rows repeating an earlier row (train)
nrow(test_raw) - length(table(key_test))      
# rows repeating an earlier row (test)
# Identical rows can be different people with the same characteristics, so
# duplicates are reported but not removed.

# Validity checks on the numeric variables and on the small categorical variables
summary(train_raw[, c("age", "education_num", "capital_gain", "capital_loss", "hours_per_week")])
table(train_raw$sex)
table(train_raw$race)
table(train_raw$relationship)
# Looking at the raw income labels (test labels end with a period)
table(train_raw$income)     
table(test_raw$income)      

# Making the labels identical in both files
train_raw$income <- ifelse(train_raw$income == " >50K", ">50K", "<=50K")
test_raw$income  <- ifelse(test_raw$income == " >50K.", ">50K", "<=50K")
table(train_raw$income)
table(test_raw$income)

##### MISSING VALUES ###########################################################
# Exact count and percentage of NA in every column
missing_summary <- function(df) {
  n_missing <- sapply(df, function(x) sum(is.na(x)))
  out <- data.frame(variable    = names(df),
                    n_missing   = n_missing,
                    pct_missing = round(100 * n_missing / nrow(df), 2))
  return(out)
}

cat("\n=== Missing values per column: adult.data ===\n")
missing_summary(train_raw)
cat("\n=== Missing values per column: adult.test ===\n")
missing_summary(test_raw)

# Number of rows with at least one missing value
has_na_train <- apply(is.na(train_raw), 1, sum) > 0
has_na_test  <- apply(is.na(test_raw), 1, sum) > 0
cat("\nRows with a missing value (train):", sum(has_na_train), "of",
    nrow(train_raw), "=", round(100 * mean(has_na_train), 2), "%\n")
cat("Rows with a missing value (test) :", sum(has_na_test), "of",
    nrow(test_raw), "=", round(100 * mean(has_na_test), 2), "%\n")

# Checking if missing values are related to income (row proportions):
# rows with a missing value have a much lower share of >50K (13.9% vs 24.9%),
# so the missing values are probably not missing completely at random
round(prop.table(table(has_na = has_na_train, income = train_raw$income), 1), 3)

##### REDUNDANT PREDICTORS #####################################################
# education and education_num should be a one-to-one mapping:
# number of non-empty cells in the cross-table = number of education labels (16)
sum(table(train_raw$education, train_raw$education_num) > 0)
length(table(train_raw$education))

# fnlwgt is a census sampling weight, not a property of the person
summary(train_raw$fnlwgt)

# Keeping every column except education (duplicate of education_num) and fnlwgt
train_data <- train_raw %>%
  select(age, workclass, education_num, marital_status, occupation,
         relationship, race, sex, capital_gain, capital_loss,
         hours_per_week, native_country, income)
test_data <- test_raw %>%
  select(age, workclass, education_num, marital_status, occupation,
         relationship, race, sex, capital_gain, capital_loss,
         hours_per_week, native_country, income)

##### HANDLING MISSING DATA ####################################################
n_train_before <- nrow(train_data)
n_test_before  <- nrow(test_data)

train_data <- na.omit(train_data)
test_data  <- na.omit(test_data)

cat("\nTraining rows:", n_train_before, "->", nrow(train_data), "\n")
cat("Test rows    :", n_test_before, "->", nrow(test_data), "\n")     
sum(is.na(train_data))
sum(is.na(test_data))

# Why complete cases?
# Only about 7.4% of the rows are removed.
# The overall share of >50K hardly changes (24.08% -> 24.89%).
# The counts agree with adult.names (30162 train, 15060 test).
# Limitation: rows with missing values are mostly low earners (13.9% earn >50K).

# native_country: 41 levels and about 91% are United-States - collapse to two
# levels so later models do not get 40 sparse dummy variables.
if (collapse_country == TRUE) {
  train_data$native_country <- ifelse(train_data$native_country == 
                                        " United-States", "United-States", 
                                      "Other")
  test_data$native_country  <- ifelse(test_data$native_country == 
                                        " United-States", "United-States", 
                                      "Other")
}

# All cleaning decisions below use the training set only; the test income is 
# not used.
# Checking the very small levels before merging them
table(train_data$income[train_data$workclass == " Without-pay"])
table(train_data$income[train_data$marital_status == " Married-AF-spouse"])
table(train_data$income[train_data$capital_gain == 99999])

# Without-pay (14 people, none earn >50K) could give complete separation in
# logistic regression, so merge the very small levels into the closest level.
train_data$workclass <- ifelse(train_data$workclass == " Without-pay",
                               " Self-emp-not-inc", train_data$workclass)
test_data$workclass  <- ifelse(test_data$workclass == " Without-pay",
                               " Self-emp-not-inc", test_data$workclass)

# Married-AF-spouse (21 people) is a married person living with a spouse
train_data$marital_status <- ifelse(train_data$marital_status == " Married-AF-spouse",
                                    " Married-civ-spouse", train_data$marital_status)
test_data$marital_status  <- ifelse(test_data$marital_status == " Married-AF-spouse",
                                    " Married-civ-spouse", test_data$marital_status)

##### FACTORS WITH IDENTICAL LEVELS IN TRAIN AND TEST ##########################
# Stack train and test, create the factors once (so both parts get exactly the
# same levels, even for a country that only occurs in one file), then split back
n_train  <- nrow(train_data)
train_id <- 1:n_train
all_data <- rbind(train_data, test_data)

all_data$workclass      <- factor(all_data$workclass)
all_data$marital_status <- factor(all_data$marital_status)
all_data$occupation     <- factor(all_data$occupation)
all_data$relationship   <- factor(all_data$relationship)
all_data$race           <- factor(all_data$race)
all_data$sex            <- factor(all_data$sex)
all_data$native_country <- factor(all_data$native_country)
all_data$income         <- factor(all_data$income)

train_data <- all_data[train_id, ]
test_data  <- all_data[-train_id, ]

dim(train_data)
dim(test_data)
# The first income level must be <=50K (the event modelled later is >50K)
table(train_data$income)
summary(train_data)
summary(test_data[, names(test_data) != "income"])   # predictors only

# Checking sparse variables and very small factor levels
mean(train_data$capital_gain == 0)     # share of people with no capital gain
mean(train_data$capital_loss == 0)     # share of people with no capital loss
sum(train_data$capital_gain == 99999)  # 99999 is a top-coded value
table(train_data$workclass)            # after merging: no Without-pay level
table(train_data$marital_status)    # after merging: no Married-AF-spouse level

# Capital gain / loss versus income (share earning >50K)
mean(train_data$income[train_data$capital_gain > 0] == ">50K")
mean(train_data$income[train_data$capital_gain == 0] == ">50K")
mean(train_data$income[train_data$capital_loss > 0] == ">50K")
mean(train_data$income[train_data$capital_loss == 0] == ">50K")

# Notes:
# capital_gain and capital_loss are zero for about 92% and 95% of people, so
# both are highly skewed.
# All 148 people with capital_gain = 99999 (a top-coded value) earn >50K.
# People with a capital gain or loss are much more likely to earn >50K
# (63% and 52%) than people with none (21% and 24%).
# Relationships between the explanatory variables (training set):
# If predictors are strongly related, coefficients become hard to interpret.
cor(cbind(train_data$age, train_data$education_num, train_data$hours_per_week))
round(prop.table(table(train_data$marital_status, train_data$relationship), 
                 1), 2)
# Notes: marital_status and relationship are strongly related (for example
# Husband and Wife are married), so their separate effects must be interpreted 
# with care.

##### SUMMARY OF DATA QUALITY CHECKING #########################################
# adult.data has 32561 rows and adult.test has 16281 rows, both with 15 columns.
# Missing values occur only in workclass (5.6%), occupation (5.7%) and
# native_country (1.8%); the rows with a missing value (7.4% and 7.5%) were
# removed, leaving 30162 training and 15060 test rows.
# Exact duplicates (24 in train, 5 in test) were reported but kept.
# All values are valid: age 17-90, education_num 1-16, hours_per_week 1-99.
# education (same information as education_num) and fnlwgt (a sampling weight)
# were dropped; native_country was collapsed to United-States / Other; the
# tiny levels Without-pay and Married-AF-spouse were merged.

##### CLASS BALANCE ############################################################
cat("\n=== Raw training file (before removing missing rows) ===\n")
bal_raw <- table(train_raw$income)
bal_raw
round(100 * prop.table(bal_raw), 2)

cat("\n=== Clean training set ===\n")
bal_train <- table(train_data$income)
bal_train
bal_pct_train <- round(100 * prop.table(bal_train), 2)
bal_pct_train

# The test labels are not looked at here. They are used only once, for the
# final evaluation of each model.

# Imbalance ratio (<=50K : >50K) in the training set, and the baseline: the
# accuracy of a classifier that always predicts "<=50K" (from the training set)
round(bal_train["<=50K"] / bal_train[">50K"], 2)
bal_pct_train["<=50K"]

##### EXPLORATORY PLOTS ########################################################
# Plot 1: class balance of income
p1 <- ggplot(train_data) + aes(x = income) +
  geom_bar(fill = "royalblue", color = "grey75") +
  annotate("text", x = 1:2, y = as.numeric(bal_train) / 2,
           label = paste0(as.numeric(bal_train), " (",
                          as.numeric(bal_pct_train), "%)"),
           color = "white") +
  theme_minimal() +
  labs(title = "Class balance of income (training set)",
       x = "Annual income", y = "Number of individuals")
p1

# Notes:
# About 75% earn <=50K and 25% earn >50K (ratio about 3 : 1).
# The classes are imbalanced, so accuracy alone is not enough.

# Plot 2: age distribution within each income class
p2 <- ggplot(train_data) + aes(age) +
  geom_histogram(binwidth = 5, fill = "royalblue", color = "grey75") +
  facet_wrap(~ income) +
  theme_minimal() +
  labs(title = "Age distribution by income class (training set)",
       x = "Age (years)", y = "Number of individuals")
p2

# Notes:
# <=50K is strongly right-skewed with a peak around 25-30 years.
# >50K is roughly symmetric, centred around 40-50 years, and has very few people 
# under 25.

# Plot 3: hours worked per week by income class
p3 <- ggplot(train_data) + aes(y = hours_per_week, x = income) +
  geom_boxplot(fill = "royalblue", color = "grey75") +
  theme_minimal() +
  labs(title = "Hours worked per week by income class (training set)",
       x = "Annual income", y = "Hours per week")
p3

# Notes:
# Most people work 40 hours per week in both classes.
# People earning >50K work longer hours (box from 40 to 50).
# Both classes have many points beyond the whiskers (very short and very long 
# weeks). They are plausible values, so none are removed.

# Plot 4: proportion earning >50K at each education level
edu_summary <- train_data %>%
  group_by(education_num) %>%
  summarise(prop_high = mean(income == ">50K"))

p4 <- ggplot(edu_summary) + aes(x = education_num, y = prop_high) +
  geom_line(color = "royalblue") +
  geom_point(color = "royalblue", size = 3) +
  theme_minimal() +
  labs(title = "Proportion earning more than 50K by years of education",
       x = "Education (education_num, years)",
       y = "Proportion with income > 50K")
p4

# Notes:
# The proportion is about 5-8% up to 8 years of education, jumps at 9 (HS-grad) 
# and rises sharply from 12 to 15 years.
# Levels 15-16 (Prof-school, Doctorate) level off at about 75%.
# Level 1 (Preschool) shows 0%, but it is based on only 45 people, so it is 
# very uncertain.
table(train_data$education_num)

##### SUMMARY OF THE EDA #######################################################
# Class balance: about 75% earn <=50K and 25% earn >50K (ratio about 3 : 1), so
# accuracy alone is not enough.
# People earning >50K are older (centered at 40-50) and work longer hours (box
# from 40 to 50).
# The proportion earning >50K is about 5-8% up to 8 years of education and
# about 75% at 15-16 years.
# capital_gain and capital_loss are zero for 92% and 95% of people but are
# strongly associated with high income.
# The numeric predictors are weakly correlated (all <= 0.15), but marital_status
# and relationship are strongly related.

##### FINAL OBJECTS ############################################################
cat("\nFinal train_data:", dim(train_data), "| final test_data:", 
    dim(test_data), "\n")
names(train_data)

##### LOAD THE MODELLING PACKAGES ##############################################
library(MASS)      # stepAIC (loaded after the data cleaning, 
                   # because it masks dplyr's select)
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
varImpPlot(rf_fit, main = "Random forest variable importance")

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
x_mean <- apply(x_train_raw, 2, mean)
x_sd <- sapply(1:ncol(x_train_raw), function(j) {
  sqrt(sum((x_train_raw[, j] - x_mean[j])^2) / (nrow(x_train_raw) - 1))
})
sum(x_sd == 0)
x_train <- scale(x_train_raw, center = x_mean, scale = x_sd)
x_test  <- scale(x_test_raw,  center = x_mean, scale = x_sd)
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


##### OVERALL CONCLUSIONS ######################################################
# All four models beat the baseline accuracy of 0.7543 (always "<=50K"): test
# accuracy is 0.8472 (GLM), 0.8612 (random forest), 0.8538 (SVM) and 0.8520
# (neural network); the AUCs lie between 0.899 and 0.908. No model is clearly
# best, and the differences are small.
# The logistic regression is the easiest to interpret (odds ratios): each extra
# year of education multiplies the odds of >50K by about 1.33, being male by
# 2.36, each extra $1000 of capital gain by 1.37, each extra hour per week by
# 1.03 and each extra year of age by 1.03.
# The random forest ranks capital_gain as the most important predictor.
# At the default rule all models find only 60-64% of the >50K people; the lower
# threshold (0.249) raises sensitivity to 0.79-0.86 at the cost of accuracy and
# precision, so the choice depends on which error matters more.
# Limitations: one train/test split, complete cases only, 1994 census data, and
# the bootstrap does not include the variability from fitting the models.