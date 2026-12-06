## Getting Started

**Eco-RETINA Cloud** is a browser-based workbench to build, estimate, compare and use econometric and machine-learning models, while measuring the carbon footprint of each estimation. It is the cloud adaptation of the Eco-RETINA framework (Capilla, Alcaraz, Valarezo, García-Hiernaux & Pérez-Amaral, 2025): same core models, no installation, and a simplified set of hyperparameters.

### Quick start (5 minutes)

1. **Data**: upload a CSV file and choose the train/test ratio.
2. **Models**: choose an algorithm, the target variable (Y) and the explanatory variables (X), then click **Run model pipeline**.
3. **Compare**: every run is added to the benchmark table. Click **View Report** to open the full statistical report.
4. **Predict**: apply a trained model to a new dataset and export the predictions.

Repeat step 2 with other algorithms or settings: all runs of the session are compared side by side in **Compare**.

### What to know about the cloud version

- **Your data stays in your session.** Datasets and trained models are held in the server memory of your browser session only. Closing or reloading the page discards them (the benchmark table can be saved with **Export Session**, see *Top Bar & Navigation*).
- **Memory limits.** The server has limited RAM. The application keeps the **5 most recent runs** in memory (older runs stay in the benchmark table with their metrics, marked *not in memory*), and **EcoRETINA uses a random sample of at most 4,000 rows** when the dataset is larger (a warning is displayed). For very large datasets, use the desktop version of Eco-RETINA.
- **Simplified settings.** Some options of the desktop version (Excel/JSON import, scaling, categorical encoding, run renaming…) are not available in the cloud version.

## Top Bar & Navigation

### Navigation menu (left)

The menu on the left gives access to every section. The **menu** icon (three lines, upper-left corner) hides or shows it; on a small screen it opens over the page.

- **Workspace** – **Data**, **Models**, **Compare** and **Predict**, the four steps of the analysis.
- **Tools** – **Activity log** (a timestamped trace of every action: imports, filters, runs, AI connections) and **User manual** (this manual). **Manual chapters** lists the chapters: click one to open it.
- At the bottom: the authors of Eco-RETINA Cloud and of the original Eco-RETINA.

### Header buttons

The icons on the right of the top bar show their name when hovered.

- **Undo / Redo** (curved arrows) – revert or restore the last modifications of the dataset (outlier filters, actions performed by the AI Copilot). The last **3** states are kept.
- **Export session** (download arrow) – downloads a `.json` file with the benchmark table and the metrics of every run.
- **Restore session** (file with an arrow) – reloads a session file. Only the benchmark table is restored: models are not saved in the file, so **View Report** and **Predict** are not available for restored runs.
- **AI Copilot** (green button) – opens the AI assistant panel on the right (see *AI Copilot*).

## Data & Pre-Processing

### 1. Dataset import

- Click **Dataset import** and select a **CSV** file.
- The delimiter is detected automatically: comma `,`, semicolon `;` or tab.
- Encodings UTF-8 and Latin-1 are supported.
- The first row must contain the column names. Numeric columns are converted automatically.

**Data preparation tips**

- Explanatory variables must be numeric. Text columns can be converted into 0/1 dummies by asking the AI Copilot (see *AI Copilot*) or beforehand in a spreadsheet; a text column selected as a predictor is automatically excluded from the run, with a warning.
- At estimation time, rows with a missing target (Y) are removed and missing values in the explanatory variables are replaced by **0**. A warning tells you how many rows and values were affected. Clean or impute missing values beforehand if 0 is not meaningful.

### 2. Sample split

- **Train/Test Split** – the **Train Ratio** slider (50% to 100%, default 80%) sets the share of observations used for estimation. The remaining observations form the test sample used for out-of-sample evaluation. The split is random but reproducible (fixed seed).
- At **100%**, the test sample is the training sample itself: all metrics are in-sample.
- **K-Fold Cross Validation** – set the **Number of Folds (K)** (default 5). The data are split into K folds; the model is estimated K times, each time leaving one fold out and predicting it. The *Test* metrics then become **cross-validated metrics** computed on these out-of-fold predictions, which use every observation once as test data. The final model (coefficients, report, predictions in **Predict**) is estimated on the full sample. Cross-validation multiplies the computation time by about K+1: avoid it with EcoRETINA on large datasets.

### 3. Visualize Dataset & Statistics

Opens a window with three tabs:

- **Preview (Top 50)** – the first 50 rows.
- **Descriptive Statistics** – number of observations, mean, standard deviation, min, quartiles and max of every numeric variable.
- **Distribution Plots** – histogram of the selected variable.

### 4. Outlier management

1. Open **Outlier Filtering Options** and select a numeric variable: its descriptive statistics are displayed (count, mean, standard deviation, variance, skewness, min, quartiles, max).
2. Enter a **Lower Bound** and/or an **Upper Bound**.
3. Choose the action and click **Apply Outlier Filter**:
   - **Winsorize** – values below the lower bound are set to the lower bound, values above the upper bound to the upper bound. The sample size *N* is unchanged.
   - **Truncate** – rows outside the bounds are deleted. *N* decreases.

Every filter can be reverted with **Undo**.

## Models: Algorithms & Parameters

### 1. Choose the model and the target

- **Algorithm** – EcoRETINA, OLS, Lasso, Ridge, ElasticNet, XGBoost, Random Forest or Neural Network.
- **Target Variable (Y)** – the dependent variable.

### 2. Select the explanatory variables (X)

Two lists are available:

- **Continuous Features (X)** – pre-filled with the numeric variables having more than two distinct values.
- **Dummy Variables (X)** – pre-filled with the other variables (binary indicators).

For **EcoRETINA**, the two lists play different roles: power and non-linear transformations are applied to the continuous variables only, and dummies can be interacted with them (*Cross Dummy*). For **all other models**, the two lists are simply merged into one set of predictors. The target variable is always excluded automatically.

### 3. Run

Click **Run model pipeline**. The status line shows the progress; when the run is finished it is named `Run_HHMMSS` (time of execution) and added to the benchmark table of **Compare**.

**Stop** abandons the run in progress: the interface is released immediately and the results are discarded. Long steps (cross-validation folds, bootstrap of penalized models) are interrupted at once; a single model estimation already started finishes in the background without affecting your session.

### 4. Hyperparameters

**EcoRETINA**

| Parameter | Default | Role |
|---|---|---|
| Loss | mse | Selection criterion of candidate models: mse, mae, MAPE, AIC, BIC |
| Reg Type | linear | Final estimator: linear (OLS), logit or probit |
| Cross Dummy | False | Adds interactions between continuous variables and dummies |
| Cov Type | nonrobust | Standard errors: nonrobust, or White heteroskedasticity-robust HC0 to HC3 |
| Params (list) | [-1.0, 0.0, 1.0] | Grid of powers *a, b* used to build candidate regressors Xᵢᵃ × Xⱼᵇ from continuous variables (a power of 0 leaves a variable out of the product) |
| Max R² | 0.99 | Ceiling on the R² between candidate regressors, to avoid multicollinearity |
| Grid Step | 0.005 | Step of the R² grid used to build candidate regressor sets |
| Seed | 8 | Random seed (reproducibility) |
| Max Inst. | 100000 | Maximum number of observations used in the search |
| Max Reg | 100 | Maximum number of regressors retained |
| Chunk Size | 500 | Size of the data chunks evaluated in the search |
| Model Step | 1 | Step between evaluated model sizes |
| Handle Zeros | prevent_division | Treatment of zeros in continuous variables (see below) |
| Epsilon (Shift) | auto | Shift used by *translate* |
| Add Logs (ln) | False | Adds ln(X) transformations |
| Add ReLU | False | Adds threshold transformations max(0, X − c) to capture regime changes |

*Handle Zeros* options:

- **prevent_division** (default) – for variables containing zeros, negative powers are excluded. All observations are kept.
- **translate** – shifts the variable to strictly positive values: X' = X + |min(X)| + ε.
- **drop_rows** – removes the rows where a continuous variable equals zero.

**OLS, Lasso, Ridge, ElasticNet**

| Parameter | Default | Models | Role |
|---|---|---|---|
| Fit Intercept | True | all four | Includes a constant term β₀ |
| Alpha (Penalty) | 0.01 | Lasso, Ridge, ElasticNet | Strength of the penalty (shrinkage) |
| L1 Ratio | 0.5 | ElasticNet | Mix of L1 (Lasso) and L2 (Ridge) penalties: 1 = pure Lasso, 0 = pure Ridge |
| Max Iterations | 1000 | Lasso, Ridge, ElasticNet | Solver iteration limit |
| Tolerance | 0.0001 | Lasso, Ridge, ElasticNet | Solver convergence criterion |
| Solver | auto | Ridge | auto, svd, cholesky, lsqr, sag |

**XGBoost** – Estimators (100 trees), Max Depth (6), Learning Rate (0.1), Subsample (1.0, share of rows per tree), Colsample (1.0, share of variables per tree), Gamma (0, minimum loss reduction to split), Alpha L1 (0) and Lambda L2 (1) regularization.

**Random Forest** – Estimators (100 trees), Max Depth (12; 0 = unlimited), Min Split (2), Min Leaf (1), Max Features (1.0 = all variables, sqrt, log2).

**Neural Network (multi-layer perceptron)** – Hidden Layers (`100, 50` = two layers of 100 and 50 neurons), Activation (relu, tanh, logistic, identity), Solver (adam, sgd, lbfgs), Alpha (L2 penalty, 0.0001), Learning Rate (0.001), Max Iterations (200).

## Compare Results

### Summary tiles

Four tiles above the table summarise the session: the **best R² (test)** and the **lowest MAPE (test)** with the run that reached them, the **total emissions** of all runs, and the number of **runs in memory** (at most 5).

### Benchmark table

Each run adds one row:

| Column | Meaning |
|---|---|
| Run ID, Algorithm | Run identifier and model (with *K-fold CV* when cross-validation was used) |
| R² Train, MAPE Train | In-sample fit |
| R² Test, RMSE Test, MAPE Test | Out-of-sample accuracy (test sample) |
| Carbon (kgCO2eq) | Emissions of the estimation, measured with CodeCarbon |
| Report | **View Report** opens the detailed report of the run |

A large gap between R² Train and R² Test signals **overfitting**.

### Buttons

- **Clear Table** – empties the table.
- **Export All Residuals (CSV)** – one file with the residuals of every run of the session (see *Residuals Export*).
- **Export Comparison CSV** – downloads the benchmark table.

## Detailed Statistical Report

**View Report** opens a window with three tabs.

### 1. Statistical Report

- **Header** – run, dependent variable, number of observations and validation method (train/test split with its ratio, or K-fold cross-validation). With cross-validation, the *TEST* line is labelled *CV*.
- **Performance metrics** – R², adjusted R², RMSE and MAPE on the training and test samples; F-statistic; Shapiro-Wilk test on the test residuals; CO2 emissions.
- **Estimated parameters** (OLS, Lasso, Ridge, ElasticNet, EcoRETINA) – for each variable: coefficient, standard error, t-statistic, p-value and significance stars (\*\*\* p < 0.01, \*\* p < 0.05, \* p < 0.1).
- **Feature importance** (XGBoost, Random Forest, Neural Network) – these models have no coefficients; the report ranks the variables by importance instead.
- **Full estimation output** (OLS and EcoRETINA) – the complete statsmodels regression table: R², F-statistic, log-likelihood, AIC/BIC, 95% confidence intervals of the coefficients, Omnibus and Jarque-Bera normality tests, Durbin-Watson, condition number.

**How standard errors are computed**

| Model | Standard errors, t-statistics | F-statistic |
|---|---|---|
| OLS, EcoRETINA | Analytical, with the selected covariance type (nonrobust or HC0–HC3) | Standard F-test of joint significance |
| Lasso, Ridge, ElasticNet | Bootstrap: the model is re-estimated on 100 resamples of the training data; the standard error is the standard deviation of the 100 estimates | Approximate, computed from the training R² with the non-zero coefficients only |
| XGBoost, Random Forest, Neural Network | Not applicable | Not applicable |

For penalized models, t-statistics are **indicative only**: the penalty biases the coefficients toward zero. A Lasso or ElasticNet coefficient set exactly to zero means the variable was excluded by the model; it has no t-statistic. For logit and probit EcoRETINA models, a likelihood-ratio χ² test replaces the F-test.

**Feature importance**

- **XGBoost** – gain: average improvement of the fit brought by the splits on the variable (normalized to sum to 1).
- **Random Forest** – mean decrease in impurity (normalized to sum to 1).
- **Neural Network** – permutation importance: drop in test R² when the values of the variable are randomly shuffled (average of 5 repetitions, with its standard deviation).

### 2. Visual Formula

The estimated equation, for example:

`Y = 3.4054 + 1.9635 × (x1) − 0.5410 × (x2) + 1.6230 × (d)`

Coefficients set exactly to zero are omitted. For logit/probit EcoRETINA models, the formula is the linear index; the probability is obtained through the link function. For XGBoost, Random Forest and Neural Network, no closed-form equation exists: the tab says so.

### 3. Graphical Analysis

- **Actual vs Predicted (Test)** – each point is a test observation; the dashed line is the perfect fit and the green band a 95% interval (± 1.96 × standard deviation of the residuals).
- **Residuals Distribution** – histogram of the test residuals with the Shapiro-Wilk p-value.
- **Third panel** – for linear models and EcoRETINA, the **10 largest t-statistics** (in absolute value), with the ±1.96 significance thresholds at 5%; for XGBoost, Random Forest and Neural Network, the **10 most important variables**. Green bars are positive, red bars negative.

Below the charts, the table of parameters (or importances) can be browsed page by page.

### Residuals Export

**Download Residuals (CSV)** (in the report) saves the residuals of the run in a file named `Residuals_<RunID>_<Model>_<Target>.csv`. **Export All Residuals (CSV)** (**Compare**) saves all runs of the session in a single file with the same columns:

| Column | Content |
|---|---|
| Run_ID, Model, Target | Run identification |
| Sample | Train (in-sample), Test, or CV_OutOfFold (out-of-fold predictions, with K-fold cross-validation) |
| Row_Index | Row number in the imported dataset (first data row = 0), to merge residuals back with the original data |
| Actual, Predicted | Observed and predicted values |
| Residual | Actual − Predicted |
| Std_Residual | Residual divided by the standard deviation of the training residuals |

Typical uses: plot residuals against an explanatory variable or over time, detect observations with |Std_Residual| > 2 or 3, test for heteroskedasticity or autocorrelation in another software.

## Metrics & Interpretation

- **R²** – share of the variance of Y explained by the model. On the test sample it can be negative if the model predicts worse than the mean.
- **Adjusted R²** – R² corrected for the number of variables *p* and observations *n*: R̄² = 1 − (1 − R²) × (n − 1) / (n − p − 1). For EcoRETINA, *p* is the number of regressors retained by the algorithm.
- **RMSE** – root mean squared error, in the units of Y. Penalizes large errors.
- **MAPE** – mean absolute percentage error. Easy to read, but it explodes when Y takes values close to zero: use RMSE in that case. When Y contains zeros, MAPE is undefined and shown as N/A.
- **F-statistic** – tests the joint significance of all the explanatory variables. A p-value below 0.05 means that the variables, taken together, explain Y significantly.
- **t-statistic and p-value** – test whether a coefficient is different from zero. As a rule of thumb, |t| > 1.96 means significant at 5%.
- **Shapiro-Wilk test** – tests the normality of the test residuals. A p-value above 0.05 is consistent with normally distributed errors, which supports the validity of t- and F-tests. With large samples the test rejects normality for minor deviations: look at the histogram as well.
- **Carbon (kgCO2eq)** – emissions of the estimation measured with CodeCarbon. When the measurement is unavailable on the server, an estimate is used: 54 W × execution time × 0.385 kgCO2eq/kWh.

**Reading a benchmark**: prefer the model with the best **test** metrics; compare train and test results to detect overfitting; at similar accuracy, prefer the simpler, more interpretable and less carbon-intensive model.

## Predict (New Data)

1. **Load New Dataset** – upload a CSV file containing the **same explanatory columns** (same names) as those used to train the model. Missing values are replaced by 0 (with a warning). For EcoRETINA, a warning is also shown when a variable contains zeros that did not exist in the training data, since negative powers can then produce unreliable predictions.
2. **Select Trained Model** – choose a run. The list is refreshed when you open the tab; **Apply Model** refreshes it manually.
3. **Run Prediction** – adds a column `Predicted_<Target>_<RunID>` to the dataset.
4. **Visualize Results** – shows the first 50 rows. If the file also contains the target variable, the out-of-sample R², RMSE and MAPE are computed, with an actual vs predicted chart and the distribution of the prediction errors.
5. **Export Prediction to CSV** – downloads the dataset with the predictions.

Several models can be applied successively to the same file: each adds its own prediction column.

## AI Copilot

The AI Copilot is an assistant acting as an econometrician and a guide to the workbench.

### Connection

1. Click **AI Copilot** (top right).
2. Choose a provider and paste your API key:

| Provider | Model used | Where to get a key |
|---|---|---|
| Google Gemini | gemini-2.5-flash | Google AI Studio (key starting with `AIza`) |
| OpenAI (ChatGPT) | gpt-4o-mini | OpenAI Platform (`sk-…`) |
| Groq | llama-3.3-70b-versatile | Groq Cloud Console (`gsk_…`) |
| Claude (Anthropic) | claude-sonnet-5-5 | Anthropic Console (`sk-ant-…`) |

3. Click **Connect AI Agent**, then type your question and press **Send** (or Enter).

The key is kept only in the memory of your session and is sent only to the chosen provider. It is never written to disk or to the activity log. Usage is billed by the provider on your account.

### What you can ask

- **Interpret the last run**: ask "Analyze my last run". The Copilot automatically receives its model, target, validation method and metrics (R², RMSE, MAPE, Shapiro-Wilk p-value, emissions) and diagnoses overfitting and residuals.
- Get help with the workbench ("how do I compare two models?").
- Discuss the specification: choice of variables, transformations, regularization, interpretation of coefficients and elasticities.

- **Modify the dataset**: ask explicitly, for example "drop the column ID", "remove the rows with missing values" or "encode the column city into dummies". The Copilot performs the action and reports it under its answer (✔ executed, or ⚠ not executed with the reason). Encoding creates k − 1 dummies, the first category being the reference; it is limited to 50 categories. Every action can be reverted with **Undo**.

With each question, the Copilot receives the **list of columns** of your dataset (names and types) and the **metrics of the last run** — never the data values themselves.

## Credits & References

**Software development and cloud deployment** – Maxime Elek and Jules Bernadac (Mines Saint-Étienne; ICAE, Universidad Complutense de Madrid).

**Supervision and methodology** – Prof. Teodosio Pérez-Amaral (Universidad Complutense de Madrid, ICAE).

**Eco-RETINA algorithm** – Javier Capilla, Ángel Alcaraz, Ángel Valarezo, Alfredo García-Hiernaux and Teodosio Pérez-Amaral.

### References

1. Capilla, J., Alcaraz, A., Valarezo, Á., García-Hiernaux, A., & Pérez-Amaral, T. (2025). *Eco-RETINA: A Green Flexible Algorithm for Model Building*. ICAE Working Paper Series, WP 2501, Universidad Complutense de Madrid.
2. Wooldridge, J. M. (2020). *Introductory Econometrics: A Modern Approach* (7th ed.). Cengage Learning.
3. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
4. White, H. (1980). A heteroskedasticity-consistent covariance matrix estimator and a direct test for heteroskedasticity. *Econometrica*, 48(4), 817–838.
5. Lacoste, A., Luccioni, A., Schmidt, V., & Dandres, T. (2019). Quantifying the carbon emissions of machine learning. *arXiv:1910.09700*.
