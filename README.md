# MAST6100 - Final Assignment

Predicting whether a person earns more than 50K a year (UCI Adult dataset)
with a logistic regression, a random forest, a radial SVM and a neural network.

# How to run
1. Put adult.data and adult.test in a folder called Data.
2. In RStudio set the working directory to the folder that contains Data
   (Session > Set Working Directory).
3. Run Scripts/4_final_script.R. R 4.6.2 is used; the packages are
   listed at the top of the file. The keras3 part installs Python 3.11 and
   TensorFlow 2.18 automatically the first time.

# Files
- Data/: adult.data and adult.test (used by the code), adult.names (description 
  of the dataset)
- Scripts/4_final_script.R: the complete analysis in one file (cleaning, EDA, 
  four models, evaluation). This is the one to run.
- Scripts/1_data_cleaning_and_analysis.R, 2_models.R, 3_deep_learning.R: the 
  project was split into different sections to make it easier to work with.
- Outputs/: the plots used in the report