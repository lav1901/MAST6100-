################################################################################
# MAST6100 - UCI Adult: data cleaning and exploratory analysis.
# The response is income (<=50K or >50K); the aim is to predict >50K.
################################################################################

##### R AND PACKAGE VERSIONS ###################################################
# R version: 4.6.2 
# dplyr: 1.2.1
# ggplot2: 4.0.3
# Installing the packages (if not done earlier):
# install.packages("dplyr"); install.packages("ggplot2")

##### USER DEFINED INPUTS ######################################################
seed_val         <- 12        # seed for every random step
collapse_country <- TRUE      # FALSE keeps all 41 countries instead of US / Other

##### Set-up ###################################################################
library(dplyr)
library(ggplot2)
set.seed(seed_val)
##### Load the data ############################################################
col_names <- c("age", "workclass", "fnlwgt", "education", "education_num",
               "marital_status", "occupation", "relationship", "race", "sex",
               "capital_gain", "capital_loss", "hours_per_week",
               "native_country", "income")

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

##### Missing values ###########################################################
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

##### Redundant predictors #####################################################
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

##### Handling missing data ####################################################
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

##### Factors with identical levels in train and test ##########################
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
table(train_data$marital_status)       # after merging: no Married-AF-spouse level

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

##### Class balance ############################################################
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

##### Exploratory plots ########################################################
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

##### Final objects ############################################################
cat("\nFinal train_data:", dim(train_data), "| final test_data:", 
    dim(test_data), "\n")
names(train_data)