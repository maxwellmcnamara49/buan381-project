#!/usr/bin/env Rscript
# BUAN/ECON 381 - replication of the interactive page, in R.
#
# WHAT THIS SCRIPT DOES
#   It loads the two cleaned datasets and the two partition files that the page exports, refits every model on
#   the page from scratch, and prints a table that compares each number with the value the page printed to its
#   console at the default settings (seed 381, 70% training, K = 5).  Any difference beyond three significant
#   digits is flagged with "<<< FLAG".  The script reproduces every number from the two cleaned datasets and the
#   exported partitions; it never draws random numbers and never recomputes the partitions.
#
#   Regression benchmark        Parts 2-3  seven models, 21 errors (+ 35 fold errors) and every coefficient
#   Classification benchmark    Parts 6-7  LPM, logit, probit, k-NN: coefficients, confusion matrices, 3 x 2 errors
#   Regression regularization   Part 4     ridge table and lasso table: lambda (or knots, or depth) tuned by cross-validation
#   Classification regulariz.   Part 8     ridge table and lasso table (tuned value, holdout error and AUC before/after)
#   Acceptance test 4           both tasks; for every regularized model (poly 1-4 and the nine-input linear model;
#                               LPM, logit, probit) the coefficients at lambda = 0 are compared, one row per coefficient,
#                               with the unregularized benchmark coefficients of Part 3 / Part 6 (both fits computed here)
#
# FILES READ (exactly these four; all downloaded from the page with its "Download ..." buttons at seed 381, 70%, K = 5;
#   in the project repository they are in the data/ folder)
#   dataset_A_college_scorecard_2997.csv   partition_A_seed381_train70_k5.csv
#   dataset_B_hmda_sample_2500.csv         partition_B_seed381_train70_k5.csv
#   The partition files hold: row_0 (0-based row of the dataset file), row_1 (1-based), set (train / holdout) and
#   fold (1..K, training rows only).  The script uses the page's rows and folds exactly.  Why it never recomputes them:
#   the page forms the regression partition by a simple shuffle with the training size rounded half up, and the
#   classification partition stratified on the outcome with each class rounded half up (1,751 training and 749
#   holdout rows); R's round() and Python's round() round halves to even, so a recomputed partition could differ.
#   The dataset files store the categorical columns as codes: control (1 public, 2 private nonprofit, 3 private
#   for-profit) and predominant_degree (1 certificate, 2 associate, 3 bachelor), exactly as the page does.
#   The script compares with the page only at those default settings; a different seed, share or K needs new files
#   and new page values.
#
# USAGE   (the script finds the four files by itself when they are in the current folder, in data/ or ../data/ of the
#          current folder, or next to the script; otherwise tell it where they are)
#   Terminal, from the project folder:      Rscript scripts/replication.R
#                                           Rscript scripts/replication.R --data path/to/the/four/csv/files
#   R or RStudio console:                   source("scripts/replication.R")
#                                           options(buan381.data = "path/to/the/four/csv/files"); source("scripts/replication.R")
#   If you paste the whole script into the console instead of using source(), first set the working directory to the folder
#   that holds the four files (setwd("data")), or set options(buan381.data = ...) as above.
#   The comparison table is saved as comparison_r.csv in the current folder (change it with --csv some_file.csv).
#   The last lines say how many values were compared and how many were flagged; the expected result is 594 compared, 0 flagged.
#
# REQUIRES  base R only (stats, utils).  No packages (no glmnet); every model is written out below.

# ----------------------------------------------------------------------------------------------------------------
# 0. Settings that must match the page
# ----------------------------------------------------------------------------------------------------------------
INTERIOR_KNOTS <- 3                    # natural cubic spline: knots at the 25th, 50th and 75th percentile of training salary
TREE_DEPTH <- 3; TREE_MIN_LEAF <- 20
KNN_DEFAULT_K <- 15                    # benchmark k, and the "before" setting of the Part 8 k-NN row
THRESHOLD <- 0.5                       # classify as denied when the score is at least 0.5
TOL <- 1e-8                            # Newton / IRLS convergence tolerance on the largest coefficient change
OUTER_MAX <- 100                       # maximum Newton iterations
INNER_TOL <- 1e-13; INNER_MAX <- 50000 # coordinate-descent tolerance and sweep limit (lasso)
KS <- seq(1, 51, by = 2)               # k-NN tuning grid 1, 3, ..., 51

# --------------------------------------------------------------------------------------------------------------
# Values the page printed to its console at the default settings (seed 381, 70% training, K = 5).
# Copied from the console output; the lasso tables come from the "Print the summary table" buttons of Parts 4 and 8.
# --------------------------------------------------------------------------------------------------------------
PAGE_REG_ERRORS <- list(   # model: (in-sample RMSE, cross-validated RMSE, holdout RMSE)
  poly1 = c(12605.1047, 12603.461868, 13154.696405),
  poly2 = c(12547.862177, 12546.987375, 13151.143872),
  poly3 = c(12542.40205, 12547.021221, 13135.686737),
  poly4 = c(12540.134773, 12554.93195, 13144.092896),
  spline = c(12482.462671, 12491.923123, 13124.77924),
  multi = c(9525.959392, 9607.340052, 10379.849066),
  tree = c(10666.160735, 11020.477911, 11889.638376))
PAGE_REG_FOLDS <- list(    # model: RMSE of each of the K validation folds
  poly1 = c(12789.776313, 12079.11155, 12218.262462, 12666.412064, 13263.746953),
  poly2 = c(12740.688934, 11945.27634, 12215.84352, 12580.631326, 13252.496754),
  poly3 = c(12752.18479, 11943.018315, 12200.500749, 12564.836364, 13274.565889),
  poly4 = c(12771.232151, 11943.67223, 12215.250425, 12558.164408, 13286.340534),
  spline = c(12660.600643, 11912.087939, 12117.881681, 12568.744921, 13200.300433),
  multi = c(10348.496883, 9069.754845, 9535.426739, 8948.924058, 10134.097736),
  tree = c(11363.531716, 10495.428062, 11030.601733, 10510.215912, 11702.612132))
PAGE_POLY_Z <- c(8311.948522, 2926.844173)   # training mean and sd of faculty_salary_monthly
PAGE_POLY <- list(         # polynomial coefficients on z, then in original dollars
  poly1 = list(z = c(53782.7183, 11204.86612), raw = c(21962.00463, 3.828309763)),
  poly2 = list(z = c(53210.64995, 10468.26859, 572.0683556), raw = c(28095.55431, 2.466490476, 6.678035498e-05)),
  poly3 = list(z = c(53385.19756, 10285.94461, 300.4489515, 75.38947366), raw = c(24870.54873, 3.554514854, -3.990548732e-05, 3.006851005e-09)),
  poly4 = list(z = c(53429.56481, 10578.79175, 245.5313645, -39.60131048, 22.47433714), raw = c(27735.92581, 2.107068932, 0.000195001167, -1.176189516e-08, 3.062587374e-13)))
PAGE_SPLINE <- list(
  knots_dollars = c(729, 6450, 7837, 9654.5, 25354),
  knots_z = c(-2.590828, -0.636163, -0.162273, 0.458703, 5.822671),
  coef = c(38939.56179, 1660.250666, 9265.575113, -82693.47904, 109531.829))
PAGE_MULTI <- data.frame(   # nine-input linear model: per standardized unit, original units
  term = c("intercept", "tuition_in_state", "faculty_salary_monthly", "instr_spend_per_fte", "pct_pell", "pct_fed_loan", "undergrad_enrollment", "pct_part_time", "control: Private nonprofit", "control: Private for-profit", "predominant_degree: Associate", "predominant_degree: Bachelor"),
  std = c(49814.66637, 4248.30161, 7198.884481, 1704.503114, -3741.052869, 3056.807409, 796.4262079, 8.295018483, -9.890306846, 4033.47698, 1706.71313, 5568.395823),
  orig = c(26892.2828, 0.2354301007, 2.459606339, 0.178075658, -208.6888347, 117.0053589, 0.09532207958, 0.3258851182, -9.890306846, 4033.47698, 1706.71313, 5568.395823), stringsAsFactors = FALSE)
PAGE_TREE <- list(         # the page prints thresholds rounded to whole dollars
  features = c("tuition_in_state", "faculty_salary_monthly", "tuition_in_state", "tuition_in_state", "faculty_salary_monthly", "faculty_salary_monthly"),
  thresholds = c(42450, 7884, 17947, 7271, 15289, 9213),
  leaf_values = c(41694, 52921, 48077, 63029, 62134, 78586, 113061),
  leaf_n = c(710, 320, 312, 477, 107, 141, 31))
PAGE_CLF_COEF <- list(     # intercept, then the 14 predictor columns
  lpm = c(0.1397061377, -0.0442089535, 0.05260487298, -0.01248608808, 0.156681964, -0.004543966838, 0.02306510971, -0.01747622019, -0.0138158054, -0.1452260365, -0.104656177, 0.1617746635, 0.2813952752, 0.1469176185, 0.1461474177),
  logit = c(-2.166457117, -0.3713324531, 0.3433141583, -0.06870086781, 1.037290718, 0.02968680601, 0.1347195709, -0.2094608166, -0.03096067833, -1.069352334, -0.6751596823, 1.133471514, 1.717712272, 1.193267887, 1.141538937),
  probit = c(-1.251971171, -0.1995293814, 0.1947869922, -0.04767184861, 0.5478251093, 0.004557389668, 0.07897746566, -0.09183740221, -0.01456599465, -0.5542047908, -0.3597364412, 0.6507333147, 1.006934635, 0.6628466139, 0.6395639689))
PAGE_CLF_IRLS <- list(logit = 7, probit = 11)  # iterations to converge
PAGE_CLF_LPM_RANGE <- c(167, 0, 1751, -0.260442, 0.853256, 75, 0, 749)   # train below 0, above 1, rows, min, max; holdout below 0, above 1, rows
PAGE_CLF_HOLDOUT <- list(  # TN, FP, FN, TP, accuracy, sensitivity, specificity, AUC (holdout, 50% threshold)
  lpm = c(563, 20, 108, 58, 0.829105, 0.349398, 0.965695, 0.772386),
  logit = c(558, 25, 97, 69, 0.837116, 0.415663, 0.957118, 0.77064),
  probit = c(558, 25, 100, 66, 0.833111, 0.39759, 0.957118, 0.77127),
  knn = c(570, 13, 116, 50, 0.82777, 0.301205, 0.977702, 0.777284))
PAGE_CLF_BENCH <- list(    # baseline: accuracy in-sample, CV, holdout; models: those three accuracies, then the three AUCs
  baseline = c(0.777841, 0.777842, 0.778371),
  lpm = c(0.840662, 0.8321, 0.829105, 0.775413, 0.762933, 0.772386),
  logit = c(0.838378, 0.834953, 0.837116, 0.776733, 0.764353, 0.77064),
  probit = c(0.836665, 0.832097, 0.833111, 0.778171, 0.764947, 0.77127),
  knn = c(0.83438, 0.825798, 0.82777, 0.866769, 0.783663, 0.777284))
PAGE_TUNE <- list(         # Part 8 tables.  lpm/logit/probit: lambda one-SE, its step, lowest-CV lambda, its step, holdout error before/after,
                           # holdout AUC before/after, CV error at the choice, its SE.  knn: k one-SE, lowest-CV k, then the same six numbers.
  ridge = list(
    lambda_max = 0.13309613,
    lpm = c(0.062753047, 46, 0.0045162469, 32, 0.170895, 0.170895, 0.772386, 0.77219, 0.171328, 0.006369),
    logit = c(0.020316032, 40, 0.0037423553, 31, 0.162884, 0.164219, 0.77064, 0.769741, 0.168471, 0.004742),
    probit = c(0.051999859, 45, 0.01155955, 37, 0.166889, 0.166889, 0.77127, 0.770402, 0.170755, 0.004942),
    knn = c(23, 9, 0.17223, 0.18024, 0.777284, 0.772696, 0.174757, 0.001642)),
  lasso = list(
    lambda_max = 0.13309613,
    lpm = c(0.0065772293, 34, 0.00032502782, 18, 0.170895, 0.166889, 0.772386, 0.772138, 0.172463, 0.007257),
    logit = c(0.01394998, 38, 0.0045162469, 32, 0.162884, 0.168224, 0.77064, 0.762126, 0.169609, 0.003797),
    probit = c(0.016834733, 39, 0.01155955, 37, 0.166889, 0.165554, 0.77127, 0.769255, 0.170744, 0.00637),
    knn = c(23, 9, 0.17223, 0.18024, 0.777284, 0.772696, 0.174757, 0.001642)))
PAGE_REG_TUNE <- list(     # Part 4 tables (regression).  poly1-4 and multi: lambda_max, lambda one-SE, its step, lowest-CV lambda, its step,
                           # holdout RMSE before/after, CV RMSE at the choice, its SE.  spline (knots) and tree (depth): one-SE value, lowest-CV value, then the last four numbers.
  ridge = list(
    poly1 = c(11204.866, 0, 0, 0, 0, 13154.696405, 13154.696405, 12603.461868, 211.893137),
    poly2 = c(11204.866, 0, 0, 0, 0, 13151.143872, 13151.143872, 12546.987375, 224.511482),
    poly3 = c(11204.866, 0, 0, 0, 0, 13135.686737, 13135.686737, 12547.021221, 229.850676),
    poly4 = c(11204.866, 0, 0, 0, 0, 13144.092896, 13144.092896, 12554.93195, 231.384607),
    spline = c(1, 3, 13124.77924, 13154.467465, 12556.833099, 222.602397),
    multi = c(11204.866, 0, 0, 0, 0, 10379.849066, 10379.849066, 9607.340052, 278.789177),
    tree = c(6, 8, 11889.638376, 10436.266889, 9771.650684, 356.143983)),
  lasso = list(
    poly1 = c(11204.866, 2064.0147, 41, 0, 0, 13154.696405, 13223.162585, 12772.89321, 202.488141),
    poly2 = c(11204.866, 1710.3309, 40, 0, 0, 13151.143872, 13194.59761, 12710.575181, 201.769453),
    poly3 = c(11204.866, 2064.0147, 41, 0, 0, 13135.686737, 13229.080116, 12769.318761, 203.386375),
    poly4 = c(11204.866, 2064.0147, 41, 22.674051, 17, 13144.092896, 13229.080116, 12769.318761, 203.386375),
    spline = c(1, 3, 13124.77924, 13154.467465, 12556.833099, 222.602397),
    multi = c(11204.866, 973.15537, 37, 70.036598, 23, 10379.849066, 10575.895683, 9865.314837, 233.027796),
    tree = c(6, 8, 11889.638376, 10436.266889, 9771.650684, 356.143983)))

# ----------------------------------------------------------------------------------------------------------------
# 1. The comparison table
# ----------------------------------------------------------------------------------------------------------------
CMP <- new.env()                       # collects (section, quantity, this script, page, agrees) rows
CMP$section <- character(); CMP$name <- character(); CMP$mine <- numeric(); CMP$page <- numeric(); CMP$ok <- logical()

# TRUE when mine and page agree to three significant digits of the page value (half a unit in the third digit)
cmp_agrees <- function(mine, page) {
  if (page == 0) return(abs(mine) < 1e-9)
  e <- floor(log10(abs(page)))
  abs(mine - page) <= 0.5 * 10^(e - 2)
}

# add one row per element; the three vectors must have the same length (never drop a value silently)
cmp_add <- function(section, names, mine, page) {
  stopifnot(length(names) == length(mine), length(mine) == length(page))
  for (i in seq_along(names)) {
    CMP$section <- c(CMP$section, section); CMP$name <- c(CMP$name, names[i])
    CMP$mine <- c(CMP$mine, as.numeric(mine[i])); CMP$page <- c(CMP$page, as.numeric(page[i]))
    CMP$ok <- c(CMP$ok, cmp_agrees(as.numeric(mine[i]), as.numeric(page[i])))
  }
}

cmp_print_section <- function(section) {
  cat("\n", strrep("=", 100), "\n", section, "\n", strrep("=", 100), "\n", sep = "")
  cat(sprintf("%-52s %18s %18s %12s\n", "quantity", "this script", "page", "difference"))
  for (i in which(CMP$section == section)) {
    cat(sprintf("%-52s %18.10g %18.10g %12.3e %s\n", CMP$name[i], CMP$mine[i], CMP$page[i], CMP$mine[i] - CMP$page[i],
                if (CMP$ok[i]) "" else "  <<< FLAG"))
  }
}

cmp_summary <- function() {
  bad <- which(!CMP$ok)
  cat("\n", strrep("=", 100), "\n", sep = "")
  cat(sprintf("SUMMARY: %d values compared, %d flagged (difference beyond three significant digits)\n", length(CMP$ok), length(bad)))
  grp <- ifelse(startsWith(CMP$section, "ACCEPTANCE"), "acceptance test 4",
         ifelse(startsWith(CMP$section, "REGRESSION REGULARIZATION"), "Part 4 regularization table", "Parts 2-3 and 6-8 (against the page)"))
  for (g in c("Parts 2-3 and 6-8 (against the page)", "Part 4 regularization table", "acceptance test 4"))
    cat(sprintf("  %-42s %4d compared, %d flagged\n", g, sum(grp == g), sum(grp == g & !CMP$ok)))
  for (i in bad) cat(sprintf("  FLAG  %s | %s | script %.10g | page %.10g\n", CMP$section[i], CMP$name[i], CMP$mine[i], CMP$page[i]))
  cat(strrep("=", 100), "\n", sep = "")
  length(bad)
}

# ----------------------------------------------------------------------------------------------------------------
# 2. Loading the page's exports
# ----------------------------------------------------------------------------------------------------------------
# Read a dataset; every numeric column becomes double.  (R reads whole-number columns as integers, and sums of
# integers overflow after about 2.1 billion, which the tree's running sums of earnings would reach.)
read_data <- function(path) {
  df <- read.csv(path, stringsAsFactors = FALSE)
  df[] <- lapply(df, function(v) if (is.numeric(v)) as.numeric(v) else v)
  df
}

# Read a partition file.  Returns training rows (ascending, 1-based), their folds (1..K), holdout rows (ascending), K.
load_partition <- function(path) {
  p <- read.csv(path, stringsAsFactors = FALSE)
  tr <- p[p$set == "train", ];   tr <- tr[order(tr$row_0), ]
  ho <- p[p$set == "holdout", ]; ho <- ho[order(ho$row_0), ]
  list(train = tr$row_0 + 1, folds = tr$fold, hold = ho$row_0 + 1, K = max(tr$fold))   # + 1: R counts rows from 1
}

# For each fold k: the rows used to fit (training rows in the other folds) and the rows validated (training rows in fold k)
fold_splits <- function(train, folds, K) {
  lapply(seq_len(K), function(k) list(fit = train[folds != k], val = train[folds == k]))
}

# ----------------------------------------------------------------------------------------------------------------
# 3. Metrics and small helpers shared by both tasks
# ----------------------------------------------------------------------------------------------------------------
sd0 <- function(v) sqrt(mean((v - mean(v))^2))                      # population standard deviation (divide by n), as on the page
col_sd0 <- function(M) apply(M, 2, sd0)                             # the same for every column of a matrix
half_up <- function(v) floor(v + 0.5)                               # the page's rounding (half up), used only to print the tree rules
rmse <- function(actual, predicted) sqrt(mean((actual - predicted)^2))
accuracy <- function(y, score, t = THRESHOLD) mean((score >= t) == (y == 1))   # 'denied' is predicted when score >= t

# Area under the ROC curve = Mann-Whitney statistic with average ranks for tied scores
auc <- function(y, score) {
  r <- rank(score)                                                   # rank() averages tied ranks by default
  n1 <- sum(y == 1); n0 <- length(y) - n1
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

# ================================================================================================================
# PART A.  REGRESSION BENCHMARK (College Scorecard; earnings; Parts 2-3)
# ================================================================================================================
regression_benchmark <- function(data_dir) {
  sec_err <- "REGRESSION: the 21 errors (RMSE, dollars)"; sec_fold <- "REGRESSION: fold RMSEs"
  sec_coef <- "REGRESSION: coefficients, knots and tree"
  df <- read_data(file.path(data_dir, "dataset_A_college_scorecard_2997.csv"))
  pa <- load_partition(file.path(data_dir, "partition_A_seed381_train70_k5.csv"))
  train <- pa$train; folds <- pa$folds; hold <- pa$hold; K <- pa$K
  cat(sprintf("Dataset A: %d rows; training %d, holdout %d, K = %d\n", nrow(df), length(train), length(hold), K))

  # ---- the columns the models read ---------------------------------------------------------------------
  y <- df$earnings
  x <- df$faculty_salary_monthly                                      # the key input (largest correlation)
  num_names <- c("tuition_in_state", "faculty_salary_monthly", "instr_spend_per_fte", "pct_pell",
                 "pct_fed_loan", "undergrad_enrollment", "pct_part_time")
  num <- as.matrix(df[, num_names])                                   # seven numeric inputs
  dum_names <- c("control: Private nonprofit", "control: Private for-profit",
                 "predominant_degree: Associate", "predominant_degree: Bachelor")
  dum <- cbind(df$control == 2, df$control == 3,                      # indicators; reference = public / certificate
               df$predominant_degree == 2, df$predominant_degree == 3) * 1
  tree_x <- cbind(num, dum)                                           # the tree sees the 11 raw columns
  lstsq <- function(X, yy) unname(lm.fit(X, yy)$coefficients)         # ordinary least squares

  # ---- model 1: polynomial of degree d in the standardized key input -----------------------------------
  fit_poly <- function(rows, d) {
    mu <- mean(x[rows]); sdv <- sd0(x[rows])                          # training mean and POPULATION sd
    design <- function(r) outer((x[r] - mu) / sdv, 0:d, "^")          # columns 1, z, z^2, ..., z^d
    beta <- lstsq(design(rows), y[rows])
    list(predict = function(r) as.vector(design(r) %*% beta), info = list(beta = beta, mu = mu, sd = sdv))
  }
  # Coefficients on x (original dollars) from coefficients on z = (x - mu) / sd, by expanding (x - mu)^k
  poly_to_dollars <- function(beta, mu, sdv) {
    out <- numeric(length(beta))
    for (k in 0:(length(beta) - 1)) for (j in 0:k) out[j + 1] <- out[j + 1] + beta[k + 1] * sdv^(-k) * choose(k, j) * (-mu)^(k - j)
    out
  }

  # ---- model 2: natural cubic spline (linear beyond the boundary knots) ---------------------------------
  # Columns 1, z, N_1..N_{K-2} with N_k = d_k - d_{K-2} and d_k = [(z - t_k)+^3 - (z - t_{K-1})+^3] / (t_{K-1} - t_k)
  spline_basis <- function(z, tk) {
    pos3 <- function(v) pmax(v, 0)^3
    Kn <- length(tk)
    d <- function(k) (pos3(z - tk[k + 1]) - pos3(z - tk[Kn])) / (tk[Kn] - tk[k + 1])      # k is 0-based as in the formula
    cbind(1, z, sapply(0:(Kn - 3), function(k) d(k) - d(Kn - 2)))
  }
  fit_spline <- function(rows, m = INTERIOR_KNOTS) {
    mu <- mean(x[rows]); sdv <- sd0(x[rows])
    q <- quantile(x[rows], probs = (1:m) / (m + 1), type = 7, names = FALSE)               # interior knots at equally spaced percentiles
    interior <- sort(unique(q))
    lo <- min(x[rows]); hi <- max(x[rows])                                                  # boundary knots = training min and max
    knots <- c(lo, interior[interior > lo & interior < hi], hi)
    tz <- (knots - mu) / sdv                                                                # knots on the z scale
    beta <- lstsq(spline_basis((x[rows] - mu) / sdv, tz), y[rows])
    list(predict = function(r) as.vector(spline_basis((x[r] - mu) / sdv, tz) %*% beta), info = list(beta = beta, knots = knots, tz = tz))
  }

  # ---- model 3: linear regression on all nine inputs -----------------------------------------------------
  fit_multi <- function(rows) {
    mu <- colMeans(num[rows, ]); sdv <- col_sd0(num[rows, ])                                # standardize the 7 numeric inputs
    design <- function(r) cbind(1, sweep(sweep(num[r, , drop = FALSE], 2, mu), 2, sdv, "/"), dum[r, , drop = FALSE])
    beta <- lstsq(design(rows), y[rows])
    list(predict = function(r) as.vector(design(r) %*% beta), info = list(beta = beta, mu = mu, sd = sdv))
  }

  # ---- model 4: regression tree, depth 3, at least 20 training rows per leaf ------------------------------
  fit_tree <- function(rows, depth = TREE_DEPTH, min_leaf = TREE_MIN_LEAF) {
    X <- tree_x[rows, , drop = FALSE]; yy <- y[rows]
    build <- function(idx, d) {
      n <- length(idx); s <- sum(yy[idx])
      node <- list(leaf = TRUE, n = n, value = s / n)                                       # a leaf predicts the mean of its rows
      if (d >= depth || n < 2 * min_leaf) return(node)
      best <- NULL; best_score <- (s * s / n) * (1 + 1e-12)                                 # a split must beat "no split" (sum of squares form)
      for (f in seq_len(ncol(X))) {                                                         # try every column ...
        ord <- order(X[idx, f])                                                             # ... with the rows sorted by that column (stable)
        xs <- X[idx, f][ord]; ys <- yy[idx][ord]
        nl <- 1:(n - 1)                                                                     # rows going left for each cut position
        sl <- cumsum(ys)[nl]                                                                # sum of y on the left
        sr <- s - sl; nr <- n - nl
        valid <- (xs[-n] != xs[-1]) & (nl >= min_leaf) & (nr >= min_leaf)                   # cut between different values, big leaves
        score <- ifelse(valid, sl * sl / nl + sr * sr / nr, -Inf)                           # minimizing SSE = maximizing this
        k <- which.max(score)                                                               # first best cut, so ties go to the lowest threshold
        if (score[k] > best_score) { best_score <- score[k]; best <- list(f = f, a = xs[k], b = xs[k + 1]) }   # strictly better: ties go to the first column
      }
      if (is.null(best)) return(node)
      thr <- (best$a + best$b) / 2                                                          # threshold midway between the two training values
      if (!(thr < best$b)) thr <- best$a
      node$leaf <- FALSE; node$feature <- best$f; node$threshold <- thr
      node$left <- build(idx[X[idx, best$f] <= thr], d + 1)
      node$right <- build(idx[X[idx, best$f] > thr], d + 1)
      node
    }
    root <- build(seq_len(length(rows)), 0)
    predict <- function(r) vapply(r, function(row) {
      nd <- root
      while (!nd$leaf) nd <- if (tree_x[row, nd$feature] <= nd$threshold) nd$left else nd$right
      nd$value
    }, numeric(1))
    list(predict = predict, info = list(root = root))
  }

  fitters <- list(poly1 = function(r) fit_poly(r, 1), poly2 = function(r) fit_poly(r, 2), poly3 = function(r) fit_poly(r, 3),
                  poly4 = function(r) fit_poly(r, 4), spline = fit_spline, multi = fit_multi, tree = fit_tree)

  # ---- the benchmark: in-sample, K-fold cross-validated, holdout ---------------------------------------
  splits <- fold_splits(train, folds, K)
  full <- list()
  for (name in names(fitters)) {
    fit <- fitters[[name]](train)                                                           # fitted on all training rows
    full[[name]] <- fit$info
    in_sample <- rmse(y[train], fit$predict(train))
    fold_rmse <- sapply(splits, function(s) rmse(y[s$val], fitters[[name]](s$fit)$predict(s$val)))   # refit without fold k, score fold k
    cv <- mean(fold_rmse)                                                                   # headline CV error = mean of the fold RMSEs
    holdout <- rmse(y[hold], fit$predict(hold))                                             # holdout rows were never used to fit
    cmp_add(sec_err, paste(name, c("in-sample", "cross-validated", "holdout")), c(in_sample, cv, holdout), PAGE_REG_ERRORS[[name]])
    cmp_add(sec_fold, sprintf("%s fold %d", name, seq_len(K)), fold_rmse, PAGE_REG_FOLDS[[name]])
  }

  # ---- coefficients ----------------------------------------------------------------------------------------
  cmp_add(sec_coef, "polynomial z: training mean of salary", full$poly1$mu, PAGE_POLY_Z[1])
  cmp_add(sec_coef, "polynomial z: training sd of salary", full$poly1$sd, PAGE_POLY_Z[2])
  for (d in 1:4) {
    info <- full[[paste0("poly", d)]]; pg <- PAGE_POLY[[paste0("poly", d)]]
    cmp_add(sec_coef, sprintf("poly%d on z: beta_%d", d, 0:d), info$beta, pg$z)
    cmp_add(sec_coef, sprintf("poly%d in dollars: beta_%d", d, 0:d), poly_to_dollars(info$beta, info$mu, info$sd), pg$raw)
  }
  sp <- full$spline
  cmp_add(sec_coef, sprintf("spline knot %d (dollars)", seq_along(sp$knots)), sp$knots, PAGE_SPLINE$knots_dollars)
  cmp_add(sec_coef, sprintf("spline knot %d (z)", seq_along(sp$tz)), sp$tz, PAGE_SPLINE$knots_z)
  cmp_add(sec_coef, sprintf("spline coefficient %d", seq_along(sp$beta) - 1), sp$beta, PAGE_SPLINE$coef)
  mi <- full$multi
  b_std <- mi$beta                                                                          # per standardized unit
  b_org <- b_std                                                                            # per original unit
  b_org[2:8] <- b_std[2:8] / mi$sd
  b_org[1] <- b_std[1] - sum(b_std[2:8] * mi$mu / mi$sd)
  for (i in seq_along(PAGE_MULTI$term)) {                                                   # one pair of rows per term, as on the page
    cmp_add(sec_coef, sprintf("nine-input %s (per standardized unit)", PAGE_MULTI$term[i]), b_std[i], PAGE_MULTI$std[i])
    cmp_add(sec_coef, sprintf("nine-input %s (original units)", PAGE_MULTI$term[i]), b_org[i], PAGE_MULTI$orig[i])
  }
  # tree: pre-order list of splits and left-to-right list of leaves (also printed as rules, like the page)
  tree_names <- c(num_names, dum_names)
  splits_found <- numeric(); leaves_val <- numeric(); leaves_n <- numeric()
  walk <- function(nd, depth) {
    pad <- strrep("    ", depth)
    if (nd$leaf) {
      leaves_val <<- c(leaves_val, nd$value); leaves_n <<- c(leaves_n, nd$n)
      cat(sprintf("%spredict $%s   (%d colleges)\n", pad, format(half_up(nd$value), big.mark = ",", scientific = FALSE), nd$n))
      return(invisible())
    }
    splits_found <<- c(splits_found, nd$threshold)
    cat(sprintf("%sif %s <= %s:\n", pad, tree_names[nd$feature],
                if (nd$threshold >= 100) format(half_up(nd$threshold), big.mark = ",", scientific = FALSE) else sprintf("%.2f", nd$threshold)))
    walk(nd$left, depth + 1); cat(sprintf("%sotherwise:\n", pad)); walk(nd$right, depth + 1)
  }
  cat("Regression tree rules (compare with the rules in the page):\n")
  walk(full$tree$root, 0)
  cmp_add(sec_coef, "tree: number of leaves", length(leaves_val), length(PAGE_TREE$leaf_values))
  cmp_add(sec_coef, sprintf("tree split %d threshold (%s)", seq_along(PAGE_TREE$features), PAGE_TREE$features), splits_found, PAGE_TREE$thresholds)
  cmp_add(sec_coef, sprintf("tree leaf %d prediction", seq_along(leaves_val)), leaves_val, PAGE_TREE$leaf_values)
  cmp_add(sec_coef, sprintf("tree leaf %d rows", seq_along(leaves_n)), leaves_n, PAGE_TREE$leaf_n)
  for (s in c(sec_err, sec_fold, sec_coef)) cmp_print_section(s)
  list(y = y, x = x, num = num, dum = dum, num_names = num_names, dum_names = dum_names, train = train, folds = folds, hold = hold, K = K,
       full = full, fit_spline = fit_spline, fit_tree = fit_tree)
}

# ================================================================================================================
# PART B.  CLASSIFICATION (HMDA 2024, San Diego County; denied; Parts 6-8)
# ================================================================================================================
# The 14 predictor columns and the fixed order used on the page
load_clf <- function(data_dir) {
  df <- read_data(file.path(data_dir, "dataset_B_hmda_sample_2500.csv"))
  num_names <- c("loan_amount", "income", "property_value", "dti", "ltv", "loan_term")
  X <- cbind(as.matrix(df[, num_names]),                                                    # 6 numeric inputs
             lien_subordinate = df$lien_subordinate, open_end_loc = df$open_end_loc,
             `loan_type: FHA` = (df$loan_type == "FHA") * 1, `loan_type: VA` = (df$loan_type == "VA") * 1,   # reference: Conventional
             `loan_purpose: Home improvement` = (df$loan_purpose == "Home improvement") * 1,                  # reference: Purchase
             `loan_purpose: Other purpose` = (df$loan_purpose == "Other purpose") * 1,
             `loan_purpose: Refinance` = (df$loan_purpose == "Refinance") * 1,
             `loan_purpose: Cash-out refinance` = (df$loan_purpose == "Cash-out refinance") * 1)
  pb <- load_partition(file.path(data_dir, "partition_B_seed381_train70_k5.csv"))
  list(X = X, y = as.numeric(df$denied), names = colnames(X), train = pb$train, folds = pb$folds, hold = pb$hold, K = pb$K)
}

# ---- linear-probability, logit and probit fits, with an optional ridge / lasso penalty --------------------------
soft <- function(v, t) sign(v) * max(abs(v) - t, 0)                    # soft-thresholding: the lasso solution of a one-variable problem

# Minimize  (1/2) b'Gb - cvec'b + lam * P(b)  over the slopes b (the intercept has been eliminated by centering).
#   ridge  P(b) = (1/2) sum b^2   ->  b = (G + lam I)^-1 cvec          (closed form)
#   lasso  P(b) = sum |b|         ->  cyclic coordinate descent        (each coordinate: soft-threshold, then divide)
#   lam = 0                       ->  plain least squares G b = cvec
solve_quadratic <- function(G, cvec, lam, pen, b0, scale = 1) {   # scale = 1 for 0/1 outcomes; the sd of earnings (dollars) for Part 4
  p <- length(cvec)
  if (lam == 0 || pen == "ridge") return(solve(G + lam * diag(p), cvec))
  b <- b0                                                              # warm start
  for (sweep_no in seq_len(INNER_MAX)) {
    biggest <- 0
    for (j in seq_len(p)) {
      r <- cvec[j] - sum(G[j, ] * b) + G[j, j] * b[j]                  # partial residual for coordinate j
      new <- soft(r, lam) / G[j, j]
      biggest <- max(biggest, abs(new - b[j]))
      b[j] <- new
    }
    if (biggest < INNER_TOL * scale) break
  }
  b[abs(b) < 1e-12 * scale] <- 0                                               # remove rounding dust so "dropped" means exactly 0
  b
}

# Linear probability model: minimize (1/2n) sum (y - a - z'b)^2 + lam * P(b).  Returns list(a, b).
fit_lpm <- function(Z, y, lam = 0, pen = "ridge", b0 = NULL, scale = 1) {
  n <- length(y)
  zbar <- colMeans(Z)
  Zc <- sweep(Z, 2, zbar)                                              # centering removes the unpenalized intercept
  G <- crossprod(Zc) / n
  cvec <- as.vector(crossprod(Zc, y - mean(y))) / n
  b <- solve_quadratic(G, cvec, lam, pen, if (is.null(b0)) numeric(ncol(Z)) else b0, scale)
  list(a = mean(y) - sum(zbar * b), b = b)
}

# Mean, IRLS weight and working response for logit / probit at the linear predictor eta
glm_pieces <- function(eta, y, link) {
  if (link == "logit") {
    mu <- 1 / (1 + exp(-eta)); w <- pmax(mu * (1 - mu), 1e-12)
    return(list(w = w, t = eta + (y - mu) / w))
  }
  mu <- pmin(pmax(pnorm(eta), 1e-12), 1 - 1e-12)                       # probit: Fisher scoring weights
  phi <- dnorm(eta)
  w <- pmax(phi^2 / (mu * (1 - mu)), 1e-12)
  list(w = w, t = eta + (y - mu) / pmax(phi, 1e-12))
}

# Negative mean log-likelihood + lam * penalty (the quantity the page minimizes; the intercept is not penalized)
glm_objective <- function(Z, y, link, a, b, lam, pen) {
  eta <- a + as.vector(Z %*% b)
  ll <- if (link == "logit") y * eta - (pmax(eta, 0) + log1p(exp(-abs(eta))))      # y*eta - log(1 + e^eta), computed stably
        else y * pnorm(eta, log.p = TRUE) + (1 - y) * pnorm(-eta, log.p = TRUE)
  penalty <- if (pen == "ridge") 0.5 * sum(b^2) else sum(abs(b))
  -mean(ll) + lam * penalty
}

# Logit or probit by penalized Newton iterations (Fisher scoring for probit).  Each iteration solves the weighted
# least-squares problem around the current fit (weights w, working response t) with the penalty added, then halves
# the step until the true objective does not increase.  Stops when the largest proposed change in any coefficient is
# below 1e-8.  Returns list(a, b, iterations, converged).
fit_glm <- function(Z, y, link, lam = 0, pen = "ridge", start = NULL) {
  n <- nrow(Z); p <- ncol(Z)
  a <- if (is.null(start)) 0 else start$a
  b <- if (is.null(start)) numeric(p) else start$b
  obj <- glm_objective(Z, y, link, a, b, lam, pen)
  for (it in seq_len(OUTER_MAX)) {
    pc <- glm_pieces(a + as.vector(Z %*% b), y, link)
    w <- pc$w; tt <- pc$t; wsum <- sum(w)
    zbar <- as.vector(crossprod(w, Z)) / wsum; tbar <- sum(w * tt) / wsum    # weighted means: eliminate the intercept
    Zc <- sweep(Z, 2, zbar)
    G <- crossprod(Zc * w, Zc) / n                                           # weighted second-moment matrix (Hessian part)
    cvec <- as.vector(crossprod(Zc * w, tt - tbar)) / n                      # weighted cross-product (gradient part)
    b_new <- solve_quadratic(G, cvec, lam, pen, b)
    a_new <- tbar - sum(zbar * b_new)
    change <- max(abs(a_new - a), abs(b_new - b))                            # proposed step, before halving
    s <- 1
    repeat {                                                                 # step halving on the true objective
      a_try <- a + s * (a_new - a); b_try <- b + s * (b_new - b)
      F_try <- glm_objective(Z, y, link, a_try, b_try, lam, pen)
      if (F_try <= obj + 1e-12 * (1 + abs(obj)) || s < 1e-10) break
      s <- s / 2
    }
    a <- a_try; b <- b_try; obj <- F_try
    if (change < TOL) return(list(a = a, b = b, iterations = it, converged = TRUE))
  }
  list(a = a, b = b, iterations = OUTER_MAX, converged = FALSE)
}

# Fitted value (LPM) or fitted probability (logit, probit) for the standardized query rows Zq
score_linear <- function(model, a, b, Zq) {
  eta <- a + as.vector(Zq %*% b)
  if (model == "lpm") eta else if (model == "logit") 1 / (1 + exp(-eta)) else pnorm(eta)
}

# ---- k-nearest neighbors ----------------------------------------------------------------------------------
# For every query row: the labels of the kmax nearest fitting rows, nearest first.  Ties in distance go to the lower
# row index because order() keeps tied elements in their original (ascending row) order.
knn_sorted_labels <- function(Zfit, yfit, Zq, kmax = 51) {
  nf <- nrow(Zfit)
  out <- vapply(seq_len(nrow(Zq)), function(i) {
    d <- rowSums((Zfit - rep(Zq[i, ], each = nf))^2)                       # squared Euclidean distance to every fitting row
    yfit[order(d)[seq_len(kmax)]]
  }, numeric(kmax))
  t(out)                                                                    # one row per query row
}
knn_scores <- function(labels, k) rowMeans(labels[, seq_len(k), drop = FALSE])   # share of denied among the k nearest rows

# Mean and population sd of the fitting rows; a constant column gets sd = 1 and later becomes all zeros
standardize <- function(X, rows) {
  mu <- colMeans(X[rows, , drop = FALSE]); sdv <- col_sd0(X[rows, , drop = FALSE])
  active <- sdv > 1e-12 * pmax(1, abs(mu))
  list(mu = mu, sd = ifelse(active, sdv, 1), active = active)
}
# the rows of X standardized with the fitting rows' statistics (constant columns become zeros)
apply_std <- function(X, rows, st) sweep(sweep(X[rows, , drop = FALSE], 2, st$mu), 2, st$sd, "/") %*% diag(as.numeric(st$active), length(st$mu))

# ---- Part 6 / 7: the benchmark ----------------------------------------------------------------------------
# Design used by LPM / logit / probit in Part 6: the 6 numeric inputs standardized, the 8 indicators left as 0/1
benchmark_design <- function(C, rows, st) {
  Z <- C$X[rows, , drop = FALSE]
  Z[, 1:6] <- sweep(sweep(Z[, 1:6, drop = FALSE], 2, st$mu[1:6]), 2, st$sd[1:6], "/")
  Z
}

classification_benchmark <- function(C) {
  sec_c <- "CLASSIFICATION: coefficients, convergence, LPM range"; sec_h <- "CLASSIFICATION: holdout confusion matrices"
  sec_b <- "CLASSIFICATION: benchmark table (accuracy and AUC)"
  X <- C$X; y <- C$y; train <- C$train; hold <- C$hold; K <- C$K
  cat(sprintf("Dataset B: %d rows; training %d, holdout %d, K = %d; denied %d of %d\n", length(y), length(train), length(hold), K, sum(y), length(y)))

  # Fit one benchmark model on fit_rows; return its scores on each set of query rows, plus the fit itself
  fit_and_score <- function(model, fit_rows, query_rows) {
    st <- standardize(X, fit_rows)
    if (model == "knn") {
      Zf <- apply_std(X, fit_rows, st)                                      # all 14 columns standardized
      return(list(scores = lapply(query_rows, function(q) knn_scores(knn_sorted_labels(Zf, y[fit_rows], apply_std(X, q, st)), KNN_DEFAULT_K)), fit = NULL))
    }
    Zf <- benchmark_design(C, fit_rows, st)
    fit <- if (model == "lpm") c(fit_lpm(Zf, y[fit_rows]), list(iterations = 0, converged = TRUE)) else fit_glm(Zf, y[fit_rows], model)
    list(scores = lapply(query_rows, function(q) score_linear(model, fit$a, fit$b, benchmark_design(C, q, st))), fit = fit)
  }

  splits <- fold_splits(train, C$folds, K)
  res <- list()
  for (model in c("lpm", "logit", "probit", "knn")) {
    fs <- fit_and_score(model, train, list(train, hold))                    # fit on all training rows, score both sets
    s_tr <- fs$scores[[1]]; s_ho <- fs$scores[[2]]
    fold_acc <- numeric(K); fold_auc <- numeric(K)
    for (k in seq_len(K)) {                                                 # K-fold cross-validation
      s_val <- fit_and_score(model, splits[[k]]$fit, list(splits[[k]]$val))$scores[[1]]
      fold_acc[k] <- accuracy(y[splits[[k]]$val], s_val); fold_auc[k] <- auc(y[splits[[k]]$val], s_val)
    }
    res[[model]] <- list(fit = fs$fit, s_tr = s_tr, s_ho = s_ho)
    cmp_add(sec_b, paste(model, c("accuracy in-sample", "accuracy cross-validated", "accuracy holdout", "AUC in-sample", "AUC cross-validated", "AUC holdout")),
            c(accuracy(y[train], s_tr), mean(fold_acc), accuracy(y[hold], s_ho), auc(y[train], s_tr), mean(fold_auc), auc(y[hold], s_ho)), PAGE_CLF_BENCH[[model]])
    # confusion matrix on the holdout rows at the 50% threshold
    pred <- s_ho >= THRESHOLD; act <- y[hold] == 1
    tn <- sum(!pred & !act); fp <- sum(pred & !act); fn <- sum(!pred & act); tp <- sum(pred & act)
    cmp_add(sec_h, paste(model, c("TN", "FP", "FN", "TP", "accuracy", "sensitivity", "specificity", "AUC")),
            c(tn, fp, fn, tp, (tp + tn) / length(hold), tp / (tp + fn), tn / (tn + fp), auc(y[hold], s_ho)), PAGE_CLF_HOLDOUT[[model]])
  }
  # always-approve baseline: accuracy is the approved share of the rows scored
  base <- c(mean(y[train] == 0), mean(sapply(splits, function(s) mean(y[s$val] == 0))), mean(y[hold] == 0))
  cmp_add(sec_b, paste("baseline", c("accuracy in-sample", "accuracy cross-validated", "accuracy holdout")), base, PAGE_CLF_BENCH$baseline)
  # coefficients: intercept then the 14 columns (numeric inputs on the standardized scale, indicators as 0/1)
  for (model in c("lpm", "logit", "probit")) {
    f <- res[[model]]$fit
    cmp_add(sec_c, paste(model, c("intercept", C$names)), c(f$a, f$b), PAGE_CLF_COEF[[model]])
  }
  for (model in c("logit", "probit")) cmp_add(sec_c, paste(model, "iterations to converge"), res[[model]]$fit$iterations, PAGE_CLF_IRLS[[model]])
  s_tr <- res$lpm$s_tr; s_ho <- res$lpm$s_ho
  cmp_add(sec_c, c("LPM training fitted values below 0", "LPM training fitted values above 1", "LPM training rows",
                   "LPM training minimum fitted value", "LPM training maximum fitted value",
                   "LPM holdout fitted values below 0", "LPM holdout fitted values above 1", "LPM holdout rows"),
          c(sum(s_tr < 0), sum(s_tr > 1), length(s_tr), min(s_tr), max(s_tr), sum(s_ho < 0), sum(s_ho > 1), length(s_ho)), PAGE_CLF_LPM_RANGE)
  for (s in c(sec_c, sec_h, sec_b)) cmp_print_section(s)
  res
}

# ---- Part 8: ridge / lasso for the three linear models, k for k-NN ---------------------------------------------
# Part 8 standardizes ALL 14 columns with the fitting rows' mean and population sd; constant columns are dropped.
standardized_all <- function(C, fit_rows, query_rows) {
  st <- standardize(C$X, fit_rows)
  keep <- which(st$active)
  list(Zfit = apply_std(C$X, fit_rows, st)[, keep, drop = FALSE], Zq = lapply(query_rows, function(q) apply_std(C$X, q, st)[, keep, drop = FALSE]))
}

# lambda = 0, then 50 log-spaced values from 1e-4 * lambda_max to lambda_max, lambda_max = max_j |z_j'(y - ybar)| / n
lambda_grid <- function(Z, y) {
  lmax <- max(abs(crossprod(Z, y - mean(y)))) / length(y)
  list(lmax = lmax, grid = c(0, lmax * 10^(-4 + 4 * (0:49) / 49)))
}

# Fit the model at every lambda.  The lambda = 0 fit is the unregularized one; the others are warm-started from lambda_max downward.
fit_path <- function(model, Z, y, grid, pen, scale = 1) {
  fits <- vector("list", length(grid))
  b <- numeric(ncol(Z)); start <- NULL
  for (i in length(grid):2) {                                               # large lambda first (sparse / shrunken), warm starts
    if (model == "lpm") {
      f <- fit_lpm(Z, y, grid[i], pen, b, scale); b <- f$b
    } else {
      f <- fit_glm(Z, y, model, grid[i], pen, start); stopifnot(f$converged)
      start <- list(a = f$a, b = f$b)
    }
    fits[[i]] <- list(a = f$a, b = f$b)
  }
  f0 <- if (model == "lpm") fit_lpm(Z, y, 0, pen) else fit_glm(Z, y, model, 0, pen)     # lambda = 0: OLS / maximum likelihood, cold start
  fits[[1]] <- list(a = f0$a, b = f0$b)
  fits
}

# Index of the lowest cross-validated error (ties go to the simpler setting = larger index) and of the simplest setting
# whose error is within one standard error of that minimum.  Larger index = larger lambda / larger k.
one_se_rule <- function(cv, se) {
  i_min <- max(which(cv <= min(cv) + 1e-12))
  limit <- cv[i_min] + se[i_min]
  list(i_min = i_min, i_1se = max(which(cv <= limit + 1e-12)))
}

tune_linear <- function(C, model, pen) {
  y <- C$y; train <- C$train; hold <- C$hold; K <- C$K
  sa <- standardized_all(C, train, list(hold)); Z <- sa$Zfit; Zh <- sa$Zq[[1]]
  gl <- lambda_grid(Z, y[train]); grid <- gl$grid                           # the grid comes from ALL training rows ...
  fold_err <- matrix(0, K, length(grid))
  for (k in seq_len(K)) {
    s <- fold_splits(C$train, C$folds, K)[[k]]
    sf <- standardized_all(C, s$fit, list(s$val))                           # ... but each fold re-standardizes with its own rows
    fits <- fit_path(model, sf$Zfit, y[s$fit], grid, pen)
    for (i in seq_along(grid)) fold_err[k, i] <- 1 - accuracy(y[s$val], score_linear(model, fits[[i]]$a, fits[[i]]$b, sf$Zq[[1]]))   # misclassification rate at 50%
  }
  cv <- colMeans(fold_err); se <- apply(fold_err, 2, sd) / sqrt(K)          # mean of folds; SE = sample sd / sqrt(K)
  sel <- one_se_rule(cv, se)
  full <- fit_path(model, Z, y[train], grid, pen)                           # all training rows, every lambda
  hold_metrics <- function(i) { s <- score_linear(model, full[[i]]$a, full[[i]]$b, Zh); c(1 - accuracy(y[hold], s), auc(y[hold], s)) }
  list(lmax = gl$lmax, grid = grid, i_min = sel$i_min, i_1se = sel$i_1se, cv = cv, se = se,
       before = hold_metrics(1), after = hold_metrics(sel$i_1se),           # before = lambda 0, after = one-SE choice
       fit0 = full[[1]])
}

tune_knn <- function(C) {
  y <- C$y; train <- C$train; hold <- C$hold; K <- C$K
  st <- standardize(C$X, train)
  Zt <- apply_std(C$X, train, st); Zh <- apply_std(C$X, hold, st)
  fold_err <- matrix(0, K, length(KS))
  for (k in seq_len(K)) {
    s <- fold_splits(C$train, C$folds, K)[[k]]
    s2 <- standardize(C$X, s$fit)
    lab <- knn_sorted_labels(apply_std(C$X, s$fit, s2), y[s$fit], apply_std(C$X, s$val, s2))
    for (i in seq_along(KS)) fold_err[k, i] <- 1 - accuracy(y[s$val], knn_scores(lab, KS[i]))
  }
  cv <- colMeans(fold_err); se <- apply(fold_err, 2, sd) / sqrt(K)
  sel <- one_se_rule(cv, se)
  lab_h <- knn_sorted_labels(Zt, y[train], Zh)                              # neighbors of the holdout rows among the training rows
  hm <- function(k) { s <- knn_scores(lab_h, k); c(1 - accuracy(y[hold], s), auc(y[hold], s)) }
  list(i_min = sel$i_min, i_1se = sel$i_1se, cv = cv, se = se, before = hm(KNN_DEFAULT_K), after = hm(KS[sel$i_1se]))
}

regularization_tables <- function(C) {
  knn <- tune_knn(C)
  tuned <- list()
  for (pen in c("ridge", "lasso")) {
    sec <- sprintf("REGULARIZATION TABLE, %s penalty (Part 8)", toupper(pen))
    page <- PAGE_TUNE[[pen]]
    for (model in c("lpm", "logit", "probit")) {
      t0 <- Sys.time()
      r <- tune_linear(C, model, pen)
      tuned[[paste(pen, model)]] <- r
      if (model == "lpm") cmp_add(sec, "lambda_max", r$lmax, page$lambda_max)
      vals <- c(r$grid[r$i_1se], r$i_1se - 1, r$grid[r$i_min], r$i_min - 1, r$before[1], r$after[1], r$before[2], r$after[2], r$cv[r$i_1se], r$se[r$i_1se])
      nms <- c("tuned lambda (one SE)", "tuned step (0 = lambda 0)", "lowest-CV lambda", "lowest-CV step", "holdout error before", "holdout error after",
               "holdout AUC before", "holdout AUC after", "CV error at the tuned lambda", "SE of the CV error")
      cmp_add(sec, paste(model, nms), vals, page[[model]])
      message(sprintf("  %s %s done in %.1f s", pen, model, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    }
    vals <- c(KS[knn$i_1se], KS[knn$i_min], knn$before[1], knn$after[1], knn$before[2], knn$after[2], knn$cv[knn$i_1se], knn$se[knn$i_1se])
    nms <- c("tuned k (one SE)", "lowest-CV k", "holdout error before (k = 15)", "holdout error after", "holdout AUC before", "holdout AUC after", "CV error at the tuned k", "SE of the CV error")
    cmp_add(sec, paste("knn", nms), vals, page$knn)
    cmp_print_section(sec)
  }
  tuned
}

# ================================================================================================================
# PART C.  REGRESSION REGULARIZATION (College Scorecard; Part 4)
# ================================================================================================================
REG_LAMBDA_MODELS <- c("poly1", "poly2", "poly3", "poly4", "multi")   # the models with coefficients
REG_KNOTS <- c(5, 4, 3, 2, 1)                  # spline: interior knots, listed from most to fewest (last = simplest)
REG_DEPTHS <- c(8, 7, 6, 5, 4, 3, 2, 1)        # tree: depths, from deepest to shallowest (last = simplest)

# Stage 1.  The columns the model reads.  Polynomial of degree d: z, z^2, ..., z^d with z = (salary - mean) / sd and the
# mean / sd (population) of the FITTING rows.  Nine-input model: the 7 numeric inputs standardized the same way, then the
# 4 indicator columns (0/1).
reg_base_columns <- function(R, model, fit_rows, rows) {
  if (startsWith(model, "poly")) {
    mu <- mean(R$x[fit_rows]); sdv <- sd0(R$x[fit_rows])
    z <- (R$x[rows] - mu) / sdv
    return(sapply(seq_len(as.integer(substring(model, 5))), function(k) z^k))
  }
  mu <- colMeans(R$num[fit_rows, ]); sdv <- col_sd0(R$num[fit_rows, ])
  cbind(sweep(sweep(R$num[rows, , drop = FALSE], 2, mu), 2, sdv, "/"), R$dum[rows, , drop = FALSE])
}

# Stage 2.  Standardize EVERY stage-1 column (the powers of z and the indicators as well) with the fitting rows' mean and
# population sd.  Returns the standardized fitting matrix and one standardized matrix per query set.
reg_design <- function(R, model, fit_rows, query_sets) {
  B <- as.matrix(reg_base_columns(R, model, fit_rows, fit_rows))
  m <- colMeans(B); s <- col_sd0(B)
  std <- function(M) sweep(sweep(as.matrix(M), 2, m), 2, s, "/")
  list(Z = std(B), Zq = lapply(query_sets, function(q) std(reg_base_columns(R, model, fit_rows, q))))
}

# Ridge or lasso for one of the five models with coefficients: grid, K-fold CV (RMSE), one-SE rule, holdout RMSE before and after
tune_reg_linear <- function(R, model, pen) {
  y <- R$y; train <- R$train; hold <- R$hold; K <- R$K
  d <- reg_design(R, model, train, list(hold)); Z <- d$Z; Zh <- d$Zq[[1]]
  gl <- lambda_grid(Z, y[train]); grid <- gl$grid                           # grid from ALL training rows (same formula as Part 8)
  scale <- sd0(y[train])                                                    # earnings are in dollars: tolerances scale with their sd
  fold_err <- matrix(0, K, length(grid))
  for (k in seq_len(K)) {
    s <- fold_splits(train, R$folds, K)[[k]]
    df <- reg_design(R, model, s$fit, list(s$val))                          # each fold re-standardizes with its own fitting rows
    fits <- fit_path("lpm", df$Z, y[s$fit], grid, pen, scale)
    for (i in seq_along(grid)) fold_err[k, i] <- rmse(y[s$val], fits[[i]]$a + as.vector(df$Zq[[1]] %*% fits[[i]]$b))
  }
  cv <- colMeans(fold_err); se <- apply(fold_err, 2, sd) / sqrt(K)
  sel <- one_se_rule(cv, se)
  full <- fit_path("lpm", Z, y[train], grid, pen, scale)                    # all training rows, every lambda
  hold_err <- sapply(full, function(f) rmse(y[hold], f$a + as.vector(Zh %*% f$b)))
  list(lmax = gl$lmax, grid = grid, i_min = sel$i_min, i_1se = sel$i_1se, cv = cv, se = se,
       before = hold_err[1], after = hold_err[sel$i_1se], fit0 = full[[1]])
}

# Spline (interior knots 5 ... 1) or tree (depth 8 ... 1): K-fold CV (RMSE), one-SE rule (fewest knots / shallowest tree)
tune_reg_flex <- function(R, kind) {
  y <- R$y; train <- R$train; hold <- R$hold; K <- R$K
  settings <- if (kind == "spline") REG_KNOTS else REG_DEPTHS
  fit <- if (kind == "spline") function(rows, v) R$fit_spline(rows, v) else function(rows, v) R$fit_tree(rows, v, TREE_MIN_LEAF)
  hold_err <- sapply(settings, function(v) rmse(y[hold], fit(train, v)$predict(hold)))
  fold_err <- t(sapply(fold_splits(train, R$folds, K), function(s) sapply(settings, function(v) rmse(y[s$val], fit(s$fit, v)$predict(s$val)))))
  cv <- colMeans(fold_err); se <- apply(fold_err, 2, sd) / sqrt(K)
  sel <- one_se_rule(cv, se)
  i_before <- which(settings == (if (kind == "spline") INTERIOR_KNOTS else TREE_DEPTH))
  list(settings = settings, i_min = sel$i_min, i_1se = sel$i_1se, cv = cv, se = se, before = hold_err[i_before], after = hold_err[sel$i_1se])
}

regression_regularization <- function(R) {
  out <- list()
  for (pen in c("ridge", "lasso")) {
    sec <- sprintf("REGRESSION REGULARIZATION TABLE, %s penalty (Part 4)", toupper(pen))
    page <- PAGE_REG_TUNE[[pen]]
    for (model in c("poly1", "poly2", "poly3", "poly4", "spline", "multi", "tree")) {
      t0 <- Sys.time()
      if (model %in% REG_LAMBDA_MODELS) {
        r <- tune_reg_linear(R, model, pen)
        vals <- c(r$lmax, r$grid[r$i_1se], r$i_1se - 1, r$grid[r$i_min], r$i_min - 1, r$before, r$after, r$cv[r$i_1se], r$se[r$i_1se])
        nms <- c("lambda_max", "tuned lambda (one SE)", "tuned step (0 = lambda 0)", "lowest-CV lambda", "lowest-CV step", "holdout RMSE before (lambda 0)",
                 "holdout RMSE after", "CV RMSE at the tuned lambda", "SE of the CV RMSE")
      } else {
        r <- tune_reg_flex(R, model)
        unit <- if (model == "spline") "knots" else "depth"
        vals <- c(r$settings[r$i_1se], r$settings[r$i_min], r$before, r$after, r$cv[r$i_1se], r$se[r$i_1se])
        nms <- c(paste("tuned", unit, "(one SE)"), paste("lowest-CV", unit), paste("holdout RMSE before", if (model == "spline") "(3 knots)" else "(depth 3)"),
                 "holdout RMSE after", "CV RMSE at the tuned setting", "SE of the CV RMSE")
      }
      cmp_add(sec, paste(model, nms), vals, page[[model]])
      out[[paste(pen, model)]] <- r
      message(sprintf("  %s %s done in %.1f s", pen, model, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
    }
    cmp_print_section(sec)
  }
  out
}

# ================================================================================================================
# ACCEPTANCE TEST 4.  Every regularized model at lambda = 0 must equal its unregularized benchmark fit.
# ================================================================================================================
# The regularized code fits z-scored columns (Z - m) / s of the benchmark's own columns.  Undo that:
#   a + sum b_j (c_j - m_j) / s_j  =  (a - sum b_j m_j / s_j) + sum (b_j / s_j) c_j.   Returns (intercept, slopes) on the benchmark's columns.
back_to_benchmark <- function(a, b, Zbase_fit) {
  m <- colMeans(Zbase_fit); s <- col_sd0(Zbase_fit)
  c(a - sum(b * m / s), b / s)
}

acceptance_test_4 <- function(R, reg_tuned, clf_tuned, C, clf_bench) {
  sec <- "ACCEPTANCE TEST 4: coefficients at lambda = 0 (column \"this script\") against the unregularized benchmark (column \"page\")"
  cat("\nAcceptance test 4.  For each regularized model and each penalty: the coefficients of the lambda = 0 fit of the regularization code,\n")
  cat("converted back to the parameterization of Part 3 (regression) or Part 6 (classification), against the unregularized benchmark fit\n")
  cat("computed in this same script.  In the table below, \"this script\" is the lambda = 0 coefficient and \"page\" holds the benchmark coefficient.\n")
  train <- R$train
  for (pen in c("ridge", "lasso")) {
    for (model in REG_LAMBDA_MODELS) {                                      # regression: benchmark = Part 3 least squares
      Zb <- as.matrix(reg_base_columns(R, model, train, train))
      f0 <- reg_tuned[[paste(pen, model)]]$fit0
      mine <- back_to_benchmark(f0$a, f0$b, Zb)
      nms <- c("intercept", if (startsWith(model, "poly")) sapply(seq_len(as.integer(substring(model, 5))), function(k) if (k == 1) "slope on z" else paste0("slope on z^", k)) else c(R$num_names, R$dum_names))
      cmp_add(sec, sprintf("regression %s | %s | %s", pen, model, nms), mine, R$full[[model]]$beta)
    }
    st <- standardize(C$X, C$train)
    Zb <- benchmark_design(C, C$train, st)                                  # the Part 6 columns: 6 numeric standardized, 8 indicators 0/1
    for (model in c("lpm", "logit", "probit")) {                            # classification: benchmark = Part 6 fit
      f0 <- clf_tuned[[paste(pen, model)]]$fit0
      mine <- back_to_benchmark(f0$a, f0$b, Zb)
      bf <- clf_bench[[model]]$fit
      cmp_add(sec, sprintf("classification %s | %s | %s", pen, model, c("intercept", C$names)), mine, c(bf$a, bf$b))
    }
  }
  cmp_print_section(sec)
}

REQUIRED_FILES <- c("dataset_A_college_scorecard_2997.csv", "partition_A_seed381_train70_k5.csv",
                    "dataset_B_hmda_sample_2500.csv", "partition_B_seed381_train70_k5.csv")

# folder of this script when it was started with Rscript or source(); NULL when it was pasted into the console
script_dir <- function() {
  a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (length(f) > 0) return(dirname(normalizePath(f[1], mustWork = FALSE)))
  of <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
  if (is.character(of) && length(of) == 1) return(dirname(normalizePath(of, mustWork = FALSE)))
  NULL
}

# the folder holding the four CSV files: the one the user named, else the first likely place that has all four
find_data_dir <- function(requested = NULL) {
  missing_in <- function(d) REQUIRED_FILES[!file.exists(file.path(d, REQUIRED_FILES))]
  if (!is.null(requested)) {
    miss <- missing_in(requested)
    if (length(miss) > 0)
      stop("These files are not in the data folder '", requested, "': ", paste(miss, collapse = ", "),
           ".\nCheck the path, or leave it out and let the script look in the usual places.", call. = FALSE)
    return(normalizePath(requested))
  }
  sdir <- script_dir()
  where <- unique(c(".", "data", file.path("..", "data"), if (!is.null(sdir)) c(sdir, file.path(sdir, "..", "data"))))
  for (d in where) if (length(missing_in(d)) == 0) return(normalizePath(d))
  stop("Could not find the four data files (", paste(REQUIRED_FILES, collapse = ", "), ").\n",
       "R is working in: ", getwd(), "\n",
       "Fix: set the working directory to the folder that holds them, for example setwd(\"data\"), or run\n",
       "  options(buan381.data = \"path/to/data\")  before source(\"scripts/replication.R\"), or\n",
       "  Rscript scripts/replication.R --data path/to/data", call. = FALSE)
}

main <- function() {
  t0 <- Sys.time()
  args <- commandArgs(trailingOnly = TRUE)
  opt <- function(flag, default) {
    i <- match(flag, args); if (!is.na(i)) return(args[i + 1])
    hit <- grep(paste0("^", flag, "="), args, value = TRUE)
    if (length(hit) > 0) sub(paste0("^", flag, "="), "", hit[1]) else default
  }
  data_dir <- find_data_dir(opt("--data", getOption("buan381.data")))
  out_csv <- opt("--csv", "comparison_r.csv")
  cat("BUAN/ECON 381 replication in R (", R.version.string, ")\nReading the four data files from: ", data_dir, "\n", sep = "")
  R <- regression_benchmark(data_dir)
  C <- load_clf(data_dir)
  clf_bench <- classification_benchmark(C)
  clf_tuned <- regularization_tables(C)
  reg_tuned <- regression_regularization(R)
  acceptance_test_4(R, reg_tuned, clf_tuned, C, clf_bench)
  n_bad <- cmp_summary()
  write.csv(data.frame(section = CMP$section, quantity = CMP$name, this_script = CMP$mine, page = CMP$page, agrees_3_digits = CMP$ok),
            out_csv, row.names = FALSE)
  cat("Full table saved to", out_csv, "\n")
  cat(sprintf("Finished in %.0f seconds.\n", as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  if (n_bad > 0 && !interactive()) quit(status = 1)
}

main()
