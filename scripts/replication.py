#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BUAN/ECON 381 - replication of the interactive page, in Python.

WHAT THIS SCRIPT DOES
  It loads the two cleaned datasets and the two partition files that the page exports, refits every model on
  the page from scratch, and prints a table that compares each number with the value the page printed to its
  console at the default settings (seed 381, 70% training, K = 5).  Any difference beyond three significant
  digits is flagged with "<<< FLAG".  The script reproduces every number from the two cleaned datasets and the
  exported partitions; it never draws random numbers and never recomputes the partitions.

  Regression benchmark        Parts 2-3  seven models, 21 errors (+ 35 fold errors) and every coefficient
  Classification benchmark    Parts 6-7  LPM, logit, probit, k-NN: coefficients, confusion matrices, 3 x 2 errors
  Regression regularization   Part 4     ridge table and lasso table: lambda (or knots, or depth) tuned by cross-validation
  Classification regulariz.   Part 8     ridge table and lasso table (tuned value, holdout error and AUC before/after)
  Acceptance test 4           both tasks for every regularized model (poly 1-4 and the nine-input linear model;
                              LPM, logit, probit) the coefficients at lambda = 0 are compared, one row per coefficient,
                              with the unregularized benchmark coefficients of Part 3 / Part 6 (both fits computed here)

FILES READ (exactly these four; all downloaded from the page with its "Download ..." buttons at seed 381, 70%, K = 5)
  dataset_A_college_scorecard_2997.csv   partition_A_seed381_train70_k5.csv
  dataset_B_hmda_sample_2500.csv         partition_B_seed381_train70_k5.csv
  The partition files hold: row_0 (0-based row of the dataset file), row_1, set (train / holdout) and fold (1..K,
  training rows only).  The script uses the page's rows and folds exactly.  Why it never recomputes them:
  the page forms the regression partition by a simple shuffle with the training size rounded half up, and the
  classification partition stratified on the outcome with each class rounded half up (1,751 training and 749
  holdout rows); Python's round() and R's round() round halves to even, so a recomputed partition could differ.
  The dataset files store the categorical columns as codes: control (1 public, 2 private nonprofit, 3 private
  for-profit) and predominant_degree (1 certificate, 2 associate, 3 bachelor), exactly as the page does.
  The script compares with the page only at those default settings; a different seed, share or K needs new files
  and new page values.

USAGE
  python scripts/replication.py --data folder_with_the_four_csv_files

REQUIRES  numpy, pandas, scipy.        No other packages (no scikit-learn); every model is written out below.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr          # standard normal cdf and log cdf (probit)
from scipy.spatial.distance import cdist          # Euclidean distances (k-NN)
from scipy.stats import rankdata                  # average ranks (AUC)

# --------------------------------------------------------------------------------------------------------------
# 0. Settings that must match the page
# --------------------------------------------------------------------------------------------------------------
INTERIOR_KNOTS = 3          # natural cubic spline: knots at the 25th, 50th and 75th percentile of training salary
TREE_DEPTH, TREE_MIN_LEAF = 3, 20
KNN_DEFAULT_K = 15          # benchmark k, and the "before" setting of the Part 8 k-NN row
THRESHOLD = 0.5             # classify as denied when the score is at least 0.5
TOL = 1e-8                  # Newton / IRLS convergence tolerance on the largest coefficient change
OUTER_MAX = 100             # maximum Newton iterations
INNER_TOL, INNER_MAX = 1e-13, 50000   # coordinate-descent tolerance and sweep limit (lasso)
N_LAMBDA, SPAN = 50, 1e-4   # lambda grid: 0, then 50 log-spaced values from SPAN * lambda_max to lambda_max
KS = list(range(1, 52, 2))  # k-NN tuning grid 1, 3, ..., 51

# --------------------------------------------------------------------------------------------------------------
# Values the page printed to its console at the default settings (seed 381, 70% training, K = 5).
# Copied from the console output; the lasso tables come from the "Print the summary table" buttons of Parts 4 and 8.
# --------------------------------------------------------------------------------------------------------------
PAGE_REG_ERRORS = {   # model: (in-sample RMSE, cross-validated RMSE, holdout RMSE)
    'poly1': [12605.1047, 12603.461868, 13154.696405],
    'poly2': [12547.862177, 12546.987375, 13151.143872],
    'poly3': [12542.40205, 12547.021221, 13135.686737],
    'poly4': [12540.134773, 12554.93195, 13144.092896],
    'spline': [12482.462671, 12491.923123, 13124.77924],
    'multi': [9525.959392, 9607.340052, 10379.849066],
    'tree': [10666.160735, 11020.477911, 11889.638376],
}
PAGE_REG_FOLDS = {    # model: RMSE of each of the K validation folds
    'poly1': [12789.776313, 12079.11155, 12218.262462, 12666.412064, 13263.746953],
    'poly2': [12740.688934, 11945.27634, 12215.84352, 12580.631326, 13252.496754],
    'poly3': [12752.18479, 11943.018315, 12200.500749, 12564.836364, 13274.565889],
    'poly4': [12771.232151, 11943.67223, 12215.250425, 12558.164408, 13286.340534],
    'spline': [12660.600643, 11912.087939, 12117.881681, 12568.744921, 13200.300433],
    'multi': [10348.496883, 9069.754845, 9535.426739, 8948.924058, 10134.097736],
    'tree': [11363.531716, 10495.428062, 11030.601733, 10510.215912, 11702.612132],
}
PAGE_POLY_Z = [8311.948522, 2926.844173]   # training mean and sd of faculty_salary_monthly
PAGE_POLY = {         # polynomial coefficients on z, then in original dollars
    'poly1': {'z': [53782.7183, 11204.86612], 'raw': [21962.00463, 3.828309763]},
    'poly2': {'z': [53210.64995, 10468.26859, 572.0683556], 'raw': [28095.55431, 2.466490476, 6.678035498e-05]},
    'poly3': {'z': [53385.19756, 10285.94461, 300.4489515, 75.38947366], 'raw': [24870.54873, 3.554514854, -3.990548732e-05, 3.006851005e-09]},
    'poly4': {'z': [53429.56481, 10578.79175, 245.5313645, -39.60131048, 22.47433714], 'raw': [27735.92581, 2.107068932, 0.000195001167, -1.176189516e-08, 3.062587374e-13]},
}
PAGE_SPLINE = {
    'knots_dollars': [729, 6450, 7837, 9654.5, 25354],
    'knots_z': [-2.590828, -0.636163, -0.162273, 0.458703, 5.822671],
    'coef': [38939.56179, 1660.250666, 9265.575113, -82693.47904, 109531.829],
}
PAGE_MULTI = [        # nine-input linear model: (term, per standardized unit, original units)
    ('intercept', 49814.66637, 26892.2828),
    ('tuition_in_state', 4248.30161, 0.2354301007),
    ('faculty_salary_monthly', 7198.884481, 2.459606339),
    ('instr_spend_per_fte', 1704.503114, 0.178075658),
    ('pct_pell', -3741.052869, -208.6888347),
    ('pct_fed_loan', 3056.807409, 117.0053589),
    ('undergrad_enrollment', 796.4262079, 0.09532207958),
    ('pct_part_time', 8.295018483, 0.3258851182),
    ('control: Private nonprofit', -9.890306846, -9.890306846),
    ('control: Private for-profit', 4033.47698, 4033.47698),
    ('predominant_degree: Associate', 1706.71313, 1706.71313),
    ('predominant_degree: Bachelor', 5568.395823, 5568.395823),
]
PAGE_TREE = {         # the page prints thresholds rounded to whole dollars
    'thresholds': [42450, 7884, 17947, 7271, 15289, 9213],
    'features': ['tuition_in_state', 'faculty_salary_monthly', 'tuition_in_state', 'tuition_in_state', 'faculty_salary_monthly', 'faculty_salary_monthly'],
    'leaf_values': [41694, 52921, 48077, 63029, 62134, 78586, 113061],
    'leaf_n': [710, 320, 312, 477, 107, 141, 31],
}
PAGE_CLF_COEF = {     # intercept, then the 14 predictor columns
    'lpm': [0.1397061377, -0.0442089535, 0.05260487298, -0.01248608808, 0.156681964, -0.004543966838, 0.02306510971, -0.01747622019, -0.0138158054, -0.1452260365, -0.104656177, 0.1617746635, 0.2813952752, 0.1469176185, 0.1461474177],
    'logit': [-2.166457117, -0.3713324531, 0.3433141583, -0.06870086781, 1.037290718, 0.02968680601, 0.1347195709, -0.2094608166, -0.03096067833, -1.069352334, -0.6751596823, 1.133471514, 1.717712272, 1.193267887, 1.141538937],
    'probit': [-1.251971171, -0.1995293814, 0.1947869922, -0.04767184861, 0.5478251093, 0.004557389668, 0.07897746566, -0.09183740221, -0.01456599465, -0.5542047908, -0.3597364412, 0.6507333147, 1.006934635, 0.6628466139, 0.6395639689],
}
PAGE_CLF_IRLS = {'logit': 7, 'probit': 11}  # iterations to converge
PAGE_CLF_LPM_RANGE = [167, 0, 1751, -0.260442, 0.853256, 75, 0, 749]   # train below 0, above 1, rows, min, max; holdout below 0, above 1, rows
PAGE_CLF_HOLDOUT = {  # TN, FP, FN, TP, accuracy, sensitivity, specificity, AUC (holdout, 50% threshold)
    'lpm': [563, 20, 108, 58, 0.829105, 0.349398, 0.965695, 0.772386],
    'logit': [558, 25, 97, 69, 0.837116, 0.415663, 0.957118, 0.77064],
    'probit': [558, 25, 100, 66, 0.833111, 0.39759, 0.957118, 0.77127],
    'knn': [570, 13, 116, 50, 0.82777, 0.301205, 0.977702, 0.777284],
}
PAGE_CLF_BENCH = {    # baseline: accuracy in-sample, CV, holdout; models: those three accuracies, then the three AUCs
    'baseline': [0.777841, 0.777842, 0.778371],
    'lpm': [0.840662, 0.8321, 0.829105, 0.775413, 0.762933, 0.772386],
    'logit': [0.838378, 0.834953, 0.837116, 0.776733, 0.764353, 0.77064],
    'probit': [0.836665, 0.832097, 0.833111, 0.778171, 0.764947, 0.77127],
    'knn': [0.83438, 0.825798, 0.82777, 0.866769, 0.783663, 0.777284],
}
PAGE_TUNE = {         # Part 8 tables.  lpm/logit/probit: lambda one-SE, its step, lowest-CV lambda, its step, holdout error before/after,
                      # holdout AUC before/after, CV error at the choice, its SE.  knn: k one-SE, lowest-CV k, then the same six numbers.
    'ridge': {
        'lambda_max': 0.13309613,
        'lpm': [0.062753047, 46, 0.0045162469, 32, 0.170895, 0.170895, 0.772386, 0.77219, 0.171328, 0.006369],
        'logit': [0.020316032, 40, 0.0037423553, 31, 0.162884, 0.164219, 0.77064, 0.769741, 0.168471, 0.004742],
        'probit': [0.051999859, 45, 0.01155955, 37, 0.166889, 0.166889, 0.77127, 0.770402, 0.170755, 0.004942],
        'knn': [23, 9, 0.17223, 0.18024, 0.777284, 0.772696, 0.174757, 0.001642],
    },
    'lasso': {
        'lambda_max': 0.13309613,
        'lpm': [0.0065772293, 34, 0.00032502782, 18, 0.170895, 0.166889, 0.772386, 0.772138, 0.172463, 0.007257],
        'logit': [0.01394998, 38, 0.0045162469, 32, 0.162884, 0.168224, 0.77064, 0.762126, 0.169609, 0.003797],
        'probit': [0.016834733, 39, 0.01155955, 37, 0.166889, 0.165554, 0.77127, 0.769255, 0.170744, 0.00637],
        'knn': [23, 9, 0.17223, 0.18024, 0.777284, 0.772696, 0.174757, 0.001642],
    },
}
PAGE_REG_TUNE = {     # Part 4 tables (regression).  poly1-4 and multi: lambda_max, lambda one-SE, its step, lowest-CV lambda, its step,
                      # holdout RMSE before/after, CV RMSE at the choice, its SE.  spline (knots) and tree (depth): one-SE value, lowest-CV value, then the last four numbers.
    'ridge': {
        'poly1': [11204.866, 0, 0, 0, 0, 13154.696405, 13154.696405, 12603.461868, 211.893137],
        'poly2': [11204.866, 0, 0, 0, 0, 13151.143872, 13151.143872, 12546.987375, 224.511482],
        'poly3': [11204.866, 0, 0, 0, 0, 13135.686737, 13135.686737, 12547.021221, 229.850676],
        'poly4': [11204.866, 0, 0, 0, 0, 13144.092896, 13144.092896, 12554.93195, 231.384607],
        'spline': [1, 3, 13124.77924, 13154.467465, 12556.833099, 222.602397],
        'multi': [11204.866, 0, 0, 0, 0, 10379.849066, 10379.849066, 9607.340052, 278.789177],
        'tree': [6, 8, 11889.638376, 10436.266889, 9771.650684, 356.143983],
    },
    'lasso': {
        'poly1': [11204.866, 2064.0147, 41, 0, 0, 13154.696405, 13223.162585, 12772.89321, 202.488141],
        'poly2': [11204.866, 1710.3309, 40, 0, 0, 13151.143872, 13194.59761, 12710.575181, 201.769453],
        'poly3': [11204.866, 2064.0147, 41, 0, 0, 13135.686737, 13229.080116, 12769.318761, 203.386375],
        'poly4': [11204.866, 2064.0147, 41, 22.674051, 17, 13144.092896, 13229.080116, 12769.318761, 203.386375],
        'spline': [1, 3, 13124.77924, 13154.467465, 12556.833099, 222.602397],
        'multi': [11204.866, 973.15537, 37, 70.036598, 23, 10379.849066, 10575.895683, 9865.314837, 233.027796],
        'tree': [6, 8, 11889.638376, 10436.266889, 9771.650684, 356.143983],
    },
}

# --------------------------------------------------------------------------------------------------------------
# 1. The comparison table
# --------------------------------------------------------------------------------------------------------------
class Comparison:
    """Collects (section, quantity, this script, page) rows; prints them and flags disagreements."""

    def __init__(self):
        self.rows = []

    @staticmethod
    def agrees(mine, page):
        """True when mine and page agree to three significant digits of the page value (half a unit in the third digit)."""
        if page == 0:
            return abs(mine) < 1e-9
        e = math.floor(math.log10(abs(page)))
        return abs(mine - page) <= 0.5 * 10 ** (e - 2)

    def add(self, section, name, mine, page):
        self.rows.append((section, name, float(mine), float(page), self.agrees(float(mine), float(page))))

    def add_all(self, section, names, mine, page):
        assert len(names) == len(mine) == len(page), (section, len(names), len(mine), len(page))   # never drop a value silently
        for n, a, b in zip(names, mine, page):
            self.add(section, n, a, b)

    def print_section(self, section):
        print()
        print('=' * 100)
        print(section)
        print('=' * 100)
        print('%-52s %18s %18s %12s' % ('quantity', 'this script', 'page', 'difference'))
        for sec, name, mine, page, ok in self.rows:
            if sec == section:
                print('%-52s %18.10g %18.10g %12.3e %s' % (name, mine, page, mine - page, '' if ok else '  <<< FLAG'))

    def summary(self):
        bad = [r for r in self.rows if not r[4]]
        group = lambda r: 'acceptance test 4' if r[0].startswith('ACCEPTANCE') else ('Part 4 regularization table' if r[0].startswith('REGRESSION REGULARIZATION') else 'Parts 2-3 and 6-8 (against the page)')
        print()
        print('=' * 100)
        print('SUMMARY: %d values compared, %d flagged (difference beyond three significant digits)' % (len(self.rows), len(bad)))
        for g in ('Parts 2-3 and 6-8 (against the page)', 'Part 4 regularization table', 'acceptance test 4'):
            rows = [r for r in self.rows if group(r) == g]
            print('  %-42s %4d compared, %d flagged' % (g, len(rows), sum(1 for r in rows if not r[4])))
        for sec, name, mine, page, _ in bad:
            print('  FLAG  %s | %s | script %.10g | page %.10g' % (sec, name, mine, page))
        print('=' * 100)
        return len(bad)


CMP = Comparison()


# --------------------------------------------------------------------------------------------------------------
# 2. Loading the page's exports
# --------------------------------------------------------------------------------------------------------------
def load_partition(path):
    """Read a partition file.  Returns training rows (ascending), their folds (1..K), holdout rows (ascending), K."""
    p = pd.read_csv(path)
    tr = p[p['set'] == 'train'].sort_values('row_0')
    ho = p[p['set'] == 'holdout'].sort_values('row_0')
    return tr['row_0'].to_numpy(int), tr['fold'].to_numpy(int), ho['row_0'].to_numpy(int), int(tr['fold'].max())


def fold_splits(train, folds, K):
    """For each fold k: (rows used to fit = training rows in the other folds, rows validated = training rows in fold k)."""
    return [(train[folds != k], train[folds == k]) for k in range(1, K + 1)]


# --------------------------------------------------------------------------------------------------------------
# 3. Metrics shared by both tasks
# --------------------------------------------------------------------------------------------------------------
def half_up(v):
    """Round half up (the page's rounding), not Python's round-half-to-even; used only to print the tree rules."""
    return int(math.floor(v + 0.5))


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def accuracy(y, score, t=THRESHOLD):
    """Share classified correctly when 'denied' is predicted for score >= t."""
    return float(np.mean((score >= t) == (y == 1)))


def auc(y, score):
    """Area under the ROC curve = Mann-Whitney statistic with average ranks for tied scores."""
    r = rankdata(score)                                   # average ranks
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ==============================================================================================================
# PART A.  REGRESSION BENCHMARK (College Scorecard; earnings; Parts 2-3)
# ==============================================================================================================
def regression_benchmark(data_dir):
    sec_err, sec_fold, sec_coef = 'REGRESSION: the 21 errors (RMSE, dollars)', 'REGRESSION: fold RMSEs', 'REGRESSION: coefficients, knots and tree'
    df = pd.read_csv(os.path.join(data_dir, 'dataset_A_college_scorecard_2997.csv'))
    train, folds, hold, K = load_partition(os.path.join(data_dir, 'partition_A_seed381_train70_k5.csv'))
    print('Dataset A: %d rows; training %d, holdout %d, K = %d' % (len(df), len(train), len(hold), K))

    # ---- the columns the models read ---------------------------------------------------------------------
    y = df['earnings'].to_numpy(float)
    x = df['faculty_salary_monthly'].to_numpy(float)                     # the key input (largest correlation)
    num_names = ['tuition_in_state', 'faculty_salary_monthly', 'instr_spend_per_fte', 'pct_pell',
                 'pct_fed_loan', 'undergrad_enrollment', 'pct_part_time']
    num = df[num_names].to_numpy(float)                                  # seven numeric inputs
    dum_names = ['control: Private nonprofit', 'control: Private for-profit',
                 'predominant_degree: Associate', 'predominant_degree: Bachelor']
    dum = np.column_stack([df['control'] == 2, df['control'] == 3,       # indicators; reference = public / certificate
                           df['predominant_degree'] == 2, df['predominant_degree'] == 3]).astype(float)
    tree_x = np.column_stack([num, dum])                                 # the tree sees the 11 raw columns

    # ---- model 1: polynomial of degree d in the standardized key input -----------------------------------
    def fit_poly(rows, d):
        mu, sd = x[rows].mean(), x[rows].std()                           # training mean and POPULATION sd (divide by n)
        design = lambda r: np.vander((x[r] - mu) / sd, d + 1, increasing=True)   # columns 1, z, z^2, ..., z^d
        beta = np.linalg.lstsq(design(rows), y[rows], rcond=None)[0]     # ordinary least squares
        return (lambda r: design(r) @ beta), {'beta': beta, 'mu': mu, 'sd': sd}

    def poly_to_dollars(beta, mu, sd):
        """Coefficients on x (original dollars) from coefficients on z = (x - mu) / sd, by expanding (x - mu)^k."""
        out = np.zeros(len(beta))
        for k, b in enumerate(beta):
            for j in range(k + 1):
                out[j] += b * sd ** (-k) * math.comb(k, j) * (-mu) ** (k - j)
        return out

    # ---- model 2: natural cubic spline (linear beyond the boundary knots) ---------------------------------
    def spline_basis(z, t):
        """Columns 1, z, N_1..N_{K-2} with N_k = d_k - d_{K-2} and d_k = [(z - t_k)+^3 - (z - t_{K-1})+^3] / (t_{K-1} - t_k)."""
        pos3 = lambda v: np.maximum(v, 0.0) ** 3
        Kn = len(t)
        d = lambda k: (pos3(z - t[k]) - pos3(z - t[Kn - 1])) / (t[Kn - 1] - t[k])
        return np.column_stack([np.ones_like(z), z] + [d(k) - d(Kn - 2) for k in range(Kn - 2)])

    def fit_spline(rows, m=INTERIOR_KNOTS):
        mu, sd = x[rows].mean(), x[rows].std()
        q = np.quantile(x[rows], [i / (m + 1) for i in range(1, m + 1)])          # interior knots at equally spaced percentiles
        interior = sorted(set(q.tolist()))
        lo, hi = x[rows].min(), x[rows].max()                                      # boundary knots = training min and max
        knots = [lo] + [k for k in interior if lo < k < hi] + [hi]
        t = (np.array(knots) - mu) / sd                                            # knots on the z scale
        beta = np.linalg.lstsq(spline_basis((x[rows] - mu) / sd, t), y[rows], rcond=None)[0]
        return (lambda r: spline_basis((x[r] - mu) / sd, t) @ beta), {'beta': beta, 'knots': np.array(knots), 'tz': t}

    # ---- model 3: linear regression on all nine inputs -----------------------------------------------------
    def fit_multi(rows):
        mu, sd = num[rows].mean(0), num[rows].std(0)                               # standardize the 7 numeric inputs
        design = lambda r: np.column_stack([np.ones(len(r)), (num[r] - mu) / sd, dum[r]])
        beta = np.linalg.lstsq(design(rows), y[rows], rcond=None)[0]
        return (lambda r: design(r) @ beta), {'beta': beta, 'mu': mu, 'sd': sd}

    # ---- model 4: regression tree, depth 3, at least 20 training rows per leaf ------------------------------
    def fit_tree(rows, depth=TREE_DEPTH, min_leaf=TREE_MIN_LEAF):
        X, yy = tree_x[rows], y[rows]

        def build(idx, d):
            n = len(idx)
            s = yy[idx].sum()
            node = {'n': n, 'value': s / n}                                        # a leaf predicts the mean of its rows
            if d >= depth or n < 2 * min_leaf:
                return node
            best, best_score = None, (s * s / n) * (1 + 1e-12)                     # a split must beat "no split" (sum of squares form)
            for f in range(X.shape[1]):                                            # try every column ...
                order = np.argsort(X[idx, f], kind='stable')                       # ... with the rows sorted by that column
                xs, ys = X[idx, f][order], yy[idx][order]
                nl = np.arange(1, n)                                               # rows going left for each cut position
                sl = np.cumsum(ys)[:-1]                                            # sum of y on the left
                sr, nr = s - sl, n - nl
                valid = (xs[:-1] != xs[1:]) & (nl >= min_leaf) & (nr >= min_leaf)  # cut between different values, big leaves
                score = np.where(valid, sl * sl / nl + sr * sr / nr, -np.inf)      # minimizing SSE = maximizing this
                k = int(np.argmax(score))                                          # first best cut, so ties go to the lowest threshold
                if score[k] > best_score:                                          # strictly better: ties go to the first column
                    best_score, best = score[k], (f, xs[k], xs[k + 1])
            if best is None:
                return node
            f, a, b = best
            thr = (a + b) / 2                                                      # threshold midway between the two training values
            if not thr < b:
                thr = a
            node.update(feature=f, threshold=thr,
                        left=build(idx[X[idx, f] <= thr], d + 1), right=build(idx[X[idx, f] > thr], d + 1))
            return node

        root = build(np.arange(len(rows)), 0)

        def predict(r):
            out = np.empty(len(r))
            for i, row in enumerate(r):
                nd = root
                while 'left' in nd:
                    nd = nd['left'] if tree_x[row, nd['feature']] <= nd['threshold'] else nd['right']
                out[i] = nd['value']
            return out

        return predict, {'root': root}

    fitters = {'poly1': lambda r: fit_poly(r, 1), 'poly2': lambda r: fit_poly(r, 2), 'poly3': lambda r: fit_poly(r, 3),
               'poly4': lambda r: fit_poly(r, 4), 'spline': fit_spline, 'multi': fit_multi, 'tree': fit_tree}

    # ---- the benchmark: in-sample, K-fold cross-validated, holdout ---------------------------------------
    splits = fold_splits(train, folds, K)
    full = {}
    for name, fit in fitters.items():
        predict, info = fit(train)                                                 # fitted on all training rows
        full[name] = info
        in_sample = rmse(y[train], predict(train))
        fold_rmse = [rmse(y[v], fit(f)[0](v)) for f, v in splits]                  # refit without fold k, score fold k
        cv = float(np.mean(fold_rmse))                                             # headline CV error = mean of the fold RMSEs
        holdout = rmse(y[hold], predict(hold))                                     # holdout rows were never used to fit
        CMP.add_all(sec_err, [name + ' ' + s for s in ('in-sample', 'cross-validated', 'holdout')],
                    [in_sample, cv, holdout], PAGE_REG_ERRORS[name])
        CMP.add_all(sec_fold, ['%s fold %d' % (name, k + 1) for k in range(K)], fold_rmse, PAGE_REG_FOLDS[name])

    # ---- coefficients ----------------------------------------------------------------------------------------
    CMP.add(sec_coef, 'polynomial z: training mean of salary', full['poly1']['mu'], PAGE_POLY_Z[0])
    CMP.add(sec_coef, 'polynomial z: training sd of salary', full['poly1']['sd'], PAGE_POLY_Z[1])
    for d in (1, 2, 3, 4):
        info = full['poly%d' % d]
        pz, praw = PAGE_POLY['poly%d' % d]['z'], PAGE_POLY['poly%d' % d]['raw']
        CMP.add_all(sec_coef, ['poly%d on z: beta_%d' % (d, j) for j in range(d + 1)], info['beta'], pz)
        CMP.add_all(sec_coef, ['poly%d in dollars: beta_%d' % (d, j) for j in range(d + 1)],
                    poly_to_dollars(info['beta'], info['mu'], info['sd']), praw)
    sp = full['spline']
    CMP.add_all(sec_coef, ['spline knot %d (dollars)' % (i + 1) for i in range(len(sp['knots']))], sp['knots'], PAGE_SPLINE['knots_dollars'])
    CMP.add_all(sec_coef, ['spline knot %d (z)' % (i + 1) for i in range(len(sp['tz']))], sp['tz'], PAGE_SPLINE['knots_z'])
    CMP.add_all(sec_coef, ['spline coefficient %d' % i for i in range(len(sp['beta']))], sp['beta'], PAGE_SPLINE['coef'])
    mi = full['multi']
    b_std = mi['beta']                                                             # per standardized unit
    b_org = b_std.copy()                                                           # per original unit
    b_org[1:8] = b_std[1:8] / mi['sd']
    b_org[0] = b_std[0] - np.sum(b_std[1:8] * mi['mu'] / mi['sd'])
    for i, (nm, pstd, porg) in enumerate(PAGE_MULTI):
        CMP.add(sec_coef, 'nine-input %s (per standardized unit)' % nm, b_std[i], pstd)
        CMP.add(sec_coef, 'nine-input %s (original units)' % nm, b_org[i], porg)
    # tree: pre-order list of splits and left-to-right list of leaves
    splits_found, leaves_found, tree_names = [], [], num_names + dum_names

    def walk(nd, depth):
        pad = '    ' * depth
        if 'left' not in nd:
            leaves_found.append((nd['value'], nd['n']))
            print('%spredict $%s   (%d colleges)' % (pad, format(half_up(nd['value']), ','), nd['n']))
            return
        splits_found.append(nd['threshold'])
        print('%sif %s <= %s:' % (pad, tree_names[nd['feature']], format(half_up(nd['threshold']), ',') if nd['threshold'] >= 100 else '%.2f' % nd['threshold']))
        walk(nd['left'], depth + 1)
        print('%sotherwise:' % pad)
        walk(nd['right'], depth + 1)

    print('Regression tree rules (compare with the rules in the page):')
    walk(full['tree']['root'], 0)
    CMP.add(sec_coef, 'tree: number of leaves', len(leaves_found), len(PAGE_TREE['leaf_values']))
    CMP.add_all(sec_coef, ['tree split %d threshold (%s)' % (i + 1, f) for i, f in enumerate(PAGE_TREE['features'])],
                splits_found, PAGE_TREE['thresholds'])
    CMP.add_all(sec_coef, ['tree leaf %d prediction' % (i + 1) for i in range(len(leaves_found))], [v for v, _ in leaves_found], PAGE_TREE['leaf_values'])
    CMP.add_all(sec_coef, ['tree leaf %d rows' % (i + 1) for i in range(len(leaves_found))], [n for _, n in leaves_found], PAGE_TREE['leaf_n'])
    for s in (sec_err, sec_fold, sec_coef):
        CMP.print_section(s)
    return dict(y=y, x=x, num=num, dum=dum, num_names=num_names, dum_names=dum_names, train=train, folds=folds, hold=hold, K=K, full=full,
                fit_spline=fit_spline, fit_tree=fit_tree)


# ==============================================================================================================
# PART B.  CLASSIFICATION (HMDA 2024, San Diego County; denied; Parts 6-8)
# ==============================================================================================================
class Clf:
    """The 14 predictor columns and the fixed order used on the page."""

    def __init__(self, data_dir):
        df = pd.read_csv(os.path.join(data_dir, 'dataset_B_hmda_sample_2500.csv'))
        self.df = df
        self.y = df['denied'].to_numpy(float)
        self.num_names = ['loan_amount', 'income', 'property_value', 'dti', 'ltv', 'loan_term']
        cols = [df[c].to_numpy(float) for c in self.num_names]                     # 6 numeric inputs
        cols += [df['lien_subordinate'].to_numpy(float), df['open_end_loc'].to_numpy(float)]
        cols += [(df['loan_type'] == v).to_numpy(float) for v in ('FHA', 'VA')]    # reference level: Conventional
        cols += [(df['loan_purpose'] == v).to_numpy(float)                          # reference level: Purchase
                 for v in ('Home improvement', 'Other purpose', 'Refinance', 'Cash-out refinance')]
        self.X = np.column_stack(cols)                                             # n x 14
        self.names = self.num_names + ['lien_subordinate', 'open_end_loc', 'loan_type: FHA', 'loan_type: VA',
                                       'loan_purpose: Home improvement', 'loan_purpose: Other purpose',
                                       'loan_purpose: Refinance', 'loan_purpose: Cash-out refinance']
        self.train, self.folds, self.hold, self.K = load_partition(os.path.join(data_dir, 'partition_B_seed381_train70_k5.csv'))


# ---- linear-probability, logit and probit fits, with an optional ridge / lasso penalty ----------------------
def soft(v, t):
    """Soft-thresholding operator: the lasso solution of a one-variable problem."""
    return np.sign(v) * np.maximum(np.abs(v) - t, 0.0)


def solve_quadratic(G, c, lam, pen, b0, scale=1.0):
    """
    Minimize  (1/2) b'Gb - c'b + lam * P(b)  over the slopes b (the intercept has been eliminated by centering).
      ridge  P(b) = (1/2) sum b^2   ->  b = (G + lam I)^-1 c            (closed form)
      lasso  P(b) = sum |b|         ->  cyclic coordinate descent       (each coordinate: soft-threshold, then divide)
      lam = 0                       ->  plain least squares G b = c
    """
    p = len(c)
    if lam == 0 or pen == 'ridge':
        return np.linalg.solve(G + lam * np.eye(p), c)
    b = b0.copy()                                                              # warm start
    for _ in range(INNER_MAX):
        biggest = 0.0
        for j in range(p):
            r = c[j] - G[j] @ b + G[j, j] * b[j]                               # partial residual for coordinate j
            new = soft(r, lam) / G[j, j]
            biggest = max(biggest, abs(new - b[j]))
            b[j] = new
        if biggest < INNER_TOL * scale:                                        # scale = 1 for 0/1 outcomes; sd of earnings in dollars
            break
    b[np.abs(b) < 1e-12 * scale] = 0.0                                                 # remove rounding dust so dropped means exactly 0
    return b


def fit_lpm(Z, y, lam=0.0, pen='ridge', b0=None, scale=1.0):
    """Linear probability model: minimize (1/2n) sum (y - a - z'b)^2 + lam * P(b).  Returns (a, b)."""
    n = len(y)
    zbar = Z.mean(0)
    Zc = Z - zbar                                                              # centering removes the unpenalized intercept
    G = Zc.T @ Zc / n
    c = Zc.T @ (y - y.mean()) / n
    b = solve_quadratic(G, c, lam, pen, np.zeros(Z.shape[1]) if b0 is None else b0, scale)
    return y.mean() - zbar @ b, b


def glm_pieces(eta, y, link):
    """Mean, IRLS weight and working response for logit / probit at the linear predictor eta."""
    if link == 'logit':
        mu = 1 / (1 + np.exp(-eta))
        w = np.maximum(mu * (1 - mu), 1e-12)
        return mu, w, eta + (y - mu) / w
    mu = np.clip(ndtr(eta), 1e-12, 1 - 1e-12)                                  # probit: Fisher scoring weights
    phi = np.exp(-0.5 * eta ** 2) / math.sqrt(2 * math.pi)
    w = np.maximum(phi ** 2 / (mu * (1 - mu)), 1e-12)
    return mu, w, eta + (y - mu) / np.maximum(phi, 1e-12)


def glm_objective(Z, y, link, a, b, lam, pen):
    """Negative mean log-likelihood + lam * penalty (the quantity the page minimizes; the intercept is not penalized)."""
    eta = a + Z @ b
    if link == 'logit':
        ll = y * eta - np.logaddexp(0.0, eta)
    else:
        ll = y * log_ndtr(eta) + (1 - y) * log_ndtr(-eta)
    penalty = 0.5 * np.sum(b ** 2) if pen == 'ridge' else np.sum(np.abs(b))
    return -ll.mean() + lam * penalty


def fit_glm(Z, y, link, lam=0.0, pen='ridge', start=None):
    """
    Logit or probit by penalized Newton iterations (Fisher scoring for probit).  Each iteration solves the
    weighted least-squares problem around the current fit (weights w, working response t) with the penalty added,
    then halves the step until the true objective does not increase.  Stops when the largest proposed change in
    any coefficient is below 1e-8.  Returns (intercept, slopes, iterations, converged).
    """
    n, p = Z.shape
    a, b = (0.0, np.zeros(p)) if start is None else (float(start[0]), start[1].copy())
    F = glm_objective(Z, y, link, a, b, lam, pen)
    for it in range(1, OUTER_MAX + 1):
        mu, w, t = glm_pieces(a + Z @ b, y, link)
        wsum = w.sum()
        zbar, tbar = (w @ Z) / wsum, (w @ t) / wsum                            # weighted means: eliminate the intercept
        Zc = Z - zbar
        G = (Zc * w[:, None]).T @ Zc / n                                       # weighted second-moment matrix (Hessian part)
        c = (Zc * w[:, None]).T @ (t - tbar) / n                               # weighted cross-product (gradient part)
        b_new = solve_quadratic(G, c, lam, pen, b)
        a_new = tbar - zbar @ b_new
        change = max(abs(a_new - a), np.max(np.abs(b_new - b)))                # proposed step, before halving
        s = 1.0
        while True:                                                            # step halving on the true objective
            a_try, b_try = a + s * (a_new - a), b + s * (b_new - b)
            F_try = glm_objective(Z, y, link, a_try, b_try, lam, pen)
            if F_try <= F + 1e-12 * (1 + abs(F)) or s < 1e-10:
                break
            s /= 2
        a, b, F = a_try, b_try, F_try
        if change < TOL:
            return a, b, it, True
    return a, b, OUTER_MAX, False


def score_linear(model, a, b, Zq):
    """Fitted value (LPM) or fitted probability (logit, probit) for the standardized query rows Zq."""
    eta = a + Zq @ b
    if model == 'lpm':
        return eta
    return 1 / (1 + np.exp(-eta)) if model == 'logit' else ndtr(eta)


# ---- k-nearest neighbors ----------------------------------------------------------------------------------
def knn_sorted_labels(Zfit, yfit, Zq):
    """For every query row: the labels of all fitting rows ordered by distance (ties go to the lower row index)."""
    d = cdist(Zq, Zfit)                                                        # Euclidean distances, queries x fitting rows
    order = np.argsort(d, axis=1, kind='stable')                               # stable sort keeps the ascending row order on ties
    return yfit[order]


def knn_scores(labels, k):
    """Share of denied among the k nearest rows, for every query row."""
    return labels[:, :k].mean(axis=1)


def standardize(X, rows):
    """Mean and population sd of the fitting rows; a constant column gets sd = 1 and later becomes all zeros."""
    mu, sd = X[rows].mean(0), X[rows].std(0)
    active = sd > 1e-12 * np.maximum(1.0, np.abs(mu))
    return mu, np.where(active, sd, 1.0), active


# ---- Part 6 / 7: the benchmark ----------------------------------------------------------------------------
def benchmark_design(C, rows, mu, sd):
    """Design used by LPM / logit / probit in Part 6: the 6 numeric inputs standardized, the 8 indicators left as 0/1."""
    Z = C.X[rows].copy()
    Z[:, :6] = (Z[:, :6] - mu[:6]) / sd[:6]
    return Z


def classification_benchmark(C):
    sec_c, sec_h, sec_b = 'CLASSIFICATION: coefficients, convergence, LPM range', 'CLASSIFICATION: holdout confusion matrices', 'CLASSIFICATION: benchmark table (accuracy and AUC)'
    X, y, train, hold, K = C.X, C.y, C.train, C.hold, C.K
    print('Dataset B: %d rows; training %d, holdout %d, K = %d; denied %d of %d' % (len(y), len(train), len(hold), K, y.sum(), len(y)))

    def fit_and_score(model, fit_rows, query_rows):
        """Fit one benchmark model on fit_rows; return its scores on each set of query rows, plus the fit itself."""
        if model == 'knn':
            mu, sd, active = standardize(X, fit_rows)
            Zf = np.where(active, (X[fit_rows] - mu) / sd, 0.0)                # all 14 columns standardized
            ys = y[fit_rows]
            out = [knn_scores(knn_sorted_labels(Zf, ys, np.where(active, (X[q] - mu) / sd, 0.0)), KNN_DEFAULT_K) for q in query_rows]
            return out, None
        mu, sd, _ = standardize(X, fit_rows)
        Zf = benchmark_design(C, fit_rows, mu, sd)
        if model == 'lpm':
            a, b = fit_lpm(Zf, y[fit_rows])
            info = (a, b, 0, True)
        else:
            info = fit_glm(Zf, y[fit_rows], model)
        return [score_linear(model, info[0], info[1], benchmark_design(C, q, mu, sd)) for q in query_rows], info

    splits = fold_splits(train, C.folds, K)
    results = {}
    for model in ('lpm', 'logit', 'probit', 'knn'):
        (s_tr, s_ho), info = fit_and_score(model, train, [train, hold])        # fit on all training rows, score both sets
        fold_acc, fold_auc = [], []
        for fit_rows, val_rows in splits:                                      # K-fold cross-validation
            (s_val,), _ = fit_and_score(model, fit_rows, [val_rows])
            fold_acc.append(accuracy(y[val_rows], s_val))
            fold_auc.append(auc(y[val_rows], s_val))
        results[model] = dict(info=info, s_tr=s_tr, s_ho=s_ho)
        CMP.add_all(sec_b, ['%s %s' % (model, s) for s in ('accuracy in-sample', 'accuracy cross-validated', 'accuracy holdout', 'AUC in-sample', 'AUC cross-validated', 'AUC holdout')],
                    [accuracy(y[train], s_tr), np.mean(fold_acc), accuracy(y[hold], s_ho), auc(y[train], s_tr), np.mean(fold_auc), auc(y[hold], s_ho)],
                    PAGE_CLF_BENCH[model])
        # confusion matrix on the holdout rows at the 50% threshold
        pred, act = s_ho >= THRESHOLD, y[hold] == 1
        tn, fp, fn, tp = int(np.sum(~pred & ~act)), int(np.sum(pred & ~act)), int(np.sum(~pred & act)), int(np.sum(pred & act))
        CMP.add_all(sec_h, ['%s %s' % (model, s) for s in ('TN', 'FP', 'FN', 'TP', 'accuracy', 'sensitivity', 'specificity', 'AUC')],
                    [tn, fp, fn, tp, (tp + tn) / len(hold), tp / (tp + fn), tn / (tn + fp), auc(y[hold], s_ho)], PAGE_CLF_HOLDOUT[model])
    # always-approve baseline: accuracy is the approved share of the rows scored
    base = [float(np.mean(y[train] == 0)), float(np.mean([np.mean(y[v] == 0) for _, v in splits])), float(np.mean(y[hold] == 0))]
    CMP.add_all(sec_b, ['baseline %s' % s for s in ('accuracy in-sample', 'accuracy cross-validated', 'accuracy holdout')], base, PAGE_CLF_BENCH['baseline'])
    # coefficients: intercept then the 14 columns (numeric inputs on the standardized scale, indicators as 0/1)
    for model in ('lpm', 'logit', 'probit'):
        a, b = results[model]['info'][:2]
        CMP.add_all(sec_c, ['%s %s' % (model, nm) for nm in ['intercept'] + C.names], np.concatenate([[a], b]), PAGE_CLF_COEF[model])
    for model in ('logit', 'probit'):
        CMP.add(sec_c, '%s iterations to converge' % model, results[model]['info'][2], PAGE_CLF_IRLS[model])
    s_tr, s_ho = results['lpm']['s_tr'], results['lpm']['s_ho']
    CMP.add_all(sec_c, ['LPM training fitted values below 0', 'LPM training fitted values above 1', 'LPM training rows',
                        'LPM training minimum fitted value', 'LPM training maximum fitted value',
                        'LPM holdout fitted values below 0', 'LPM holdout fitted values above 1', 'LPM holdout rows'],
                [np.sum(s_tr < 0), np.sum(s_tr > 1), len(s_tr), s_tr.min(), s_tr.max(), np.sum(s_ho < 0), np.sum(s_ho > 1), len(s_ho)], PAGE_CLF_LPM_RANGE)
    for s in (sec_c, sec_h, sec_b):
        CMP.print_section(s)
    return results


# ---- Part 8: ridge / lasso for the three linear models, k for k-NN ---------------------------------------------
def standardized_all(C, fit_rows, query_rows):
    """Part 8 standardizes ALL 14 columns with the fitting rows' mean and population sd; constant columns are dropped."""
    mu, sd, active = standardize(C.X, fit_rows)
    zs = [np.where(active, (C.X[r] - mu) / sd, 0.0)[:, active] for r in [fit_rows] + list(query_rows)]
    return zs[0], zs[1:]


def lambda_grid(Z, y):
    """lambda = 0, then 50 log-spaced values from 1e-4 * lambda_max to lambda_max, lambda_max = max_j |z_j'(y - ybar)| / n."""
    lmax = float(np.max(np.abs(Z.T @ (y - y.mean()))) / len(y))
    return lmax, np.concatenate([[0.0], lmax * 10.0 ** (-4 + 4 * np.arange(50) / 49)])


def fit_path(model, Z, y, grid, pen, scale=1.0):
    """Fit the model at every lambda.  The lambda = 0 fit is the unregularized one; the others are warm-started from lambda_max downward."""
    fits = [None] * len(grid)
    a, b, start = None, np.zeros(Z.shape[1]), None
    for i in range(len(grid) - 1, 0, -1):                                      # large lambda first (sparse / shrunken), warm starts
        if model == 'lpm':
            a, b = fit_lpm(Z, y, grid[i], pen, b, scale)
        else:
            a, b, _, ok = fit_glm(Z, y, model, grid[i], pen, start)
            start = (a, b)
            assert ok, 'Newton iterations did not converge'
        fits[i] = (a, b.copy())
    if model == 'lpm':
        fits[0] = fit_lpm(Z, y, 0.0, pen)                                      # lambda = 0: ordinary least squares
    else:
        a, b, _, ok = fit_glm(Z, y, model, 0.0, pen)                           # lambda = 0: maximum likelihood from a cold start
        fits[0] = (a, b)
    return fits


def one_se_rule(cv, se):
    """
    Index of the lowest cross-validated error (ties go to the simpler setting = larger index) and of the simplest
    setting whose error is within one standard error of that minimum.  Larger index = larger lambda / larger k.
    """
    cv = np.asarray(cv)
    i_min = int(np.max(np.where(cv <= cv.min() + 1e-12)[0]))
    limit = cv[i_min] + se[i_min]
    i_1se = int(np.max(np.where(cv <= limit + 1e-12)[0]))
    return i_min, i_1se


def tune_linear(C, model, pen):
    y, train, hold, K = C.y, C.train, C.hold, C.K
    Z, (Zh,) = standardized_all(C, train, [hold])
    lmax, grid = lambda_grid(Z, y[train])                                      # the grid comes from ALL training rows ...
    fold_err = np.zeros((K, len(grid)))
    for k, (fit_rows, val_rows) in enumerate(fold_splits(train, C.folds, K)):
        Zf, (Zv,) = standardized_all(C, fit_rows, [val_rows])                  # ... but each fold re-standardizes with its own rows
        for i, (a, b) in enumerate(fit_path(model, Zf, y[fit_rows], grid, pen)):
            fold_err[k, i] = 1 - accuracy(y[val_rows], score_linear(model, a, b, Zv))    # misclassification rate at 50%
    cv, se = fold_err.mean(0), fold_err.std(0, ddof=1) / math.sqrt(K)          # mean of folds; SE = sample sd / sqrt(K)
    i_min, i_1se = one_se_rule(cv, se)
    full = fit_path(model, Z, y[train], grid, pen)                             # all training rows, every lambda
    out = {}
    for tag, i in (('before', 0), ('after', i_1se)):                           # before = lambda 0, after = one-SE choice
        s = score_linear(model, full[i][0], full[i][1], Zh)
        out[tag] = (1 - accuracy(y[hold], s), auc(y[hold], s))
    return dict(lmax=lmax, grid=grid, i_min=i_min, i_1se=i_1se, cv=cv, se=se, before=out['before'], after=out['after'], fit0=full[0])


def tune_knn(C):
    y, train, hold, K = C.y, C.train, C.hold, C.K
    mu, sd, active = standardize(C.X, train)
    Zt = np.where(active, (C.X[train] - mu) / sd, 0.0)
    Zh = np.where(active, (C.X[hold] - mu) / sd, 0.0)
    fold_err = np.zeros((K, len(KS)))
    for k, (fit_rows, val_rows) in enumerate(fold_splits(train, C.folds, K)):
        m2, s2, a2 = standardize(C.X, fit_rows)
        lab = knn_sorted_labels(np.where(a2, (C.X[fit_rows] - m2) / s2, 0.0), y[fit_rows], np.where(a2, (C.X[val_rows] - m2) / s2, 0.0))
        for i, kk in enumerate(KS):
            fold_err[k, i] = 1 - accuracy(y[val_rows], knn_scores(lab, kk))
    cv, se = fold_err.mean(0), fold_err.std(0, ddof=1) / math.sqrt(K)
    i_min, i_1se = one_se_rule(cv, se)
    lab_h = knn_sorted_labels(Zt, y[train], Zh)                                # neighbors of the holdout rows among the training rows
    res = {}
    for tag, kk in (('before', KNN_DEFAULT_K), ('after', KS[i_1se])):
        s = knn_scores(lab_h, kk)
        res[tag] = (1 - accuracy(y[hold], s), auc(y[hold], s))
    return dict(grid=KS, i_min=i_min, i_1se=i_1se, cv=cv, se=se, before=res['before'], after=res['after'])


def regularization_tables(C):
    knn = tune_knn(C)
    tuned = {}
    for pen in ('ridge', 'lasso'):
        sec = 'REGULARIZATION TABLE, %s penalty (Part 8)' % pen.upper()
        page = PAGE_TUNE[pen]
        for model in ('lpm', 'logit', 'probit'):
            t0 = time.time()
            r = tune_linear(C, model, pen)
            tuned[(pen, model)] = r
            if model == 'lpm':
                CMP.add(sec, 'lambda_max', r['lmax'], page['lambda_max'])
            p = page[model]
            vals = [r['grid'][r['i_1se']], r['i_1se'], r['grid'][r['i_min']], r['i_min'], r['before'][0], r['after'][0], r['before'][1], r['after'][1],
                    r['cv'][r['i_1se']], r['se'][r['i_1se']]]
            names = ['tuned lambda (one SE)', 'tuned step (0 = lambda 0)', 'lowest-CV lambda', 'lowest-CV step', 'holdout error before', 'holdout error after',
                     'holdout AUC before', 'holdout AUC after', 'CV error at the tuned lambda', 'SE of the CV error']
            CMP.add_all(sec, ['%s %s' % (model, n) for n in names], vals, p)
            print('  %s %s done in %.1f s' % (pen, model, time.time() - t0), file=sys.stderr)
        p = PAGE_TUNE[pen]['knn']
        vals = [KS[knn['i_1se']], KS[knn['i_min']], knn['before'][0], knn['after'][0], knn['before'][1], knn['after'][1], knn['cv'][knn['i_1se']], knn['se'][knn['i_1se']]]
        names = ['tuned k (one SE)', 'lowest-CV k', 'holdout error before (k = 15)', 'holdout error after', 'holdout AUC before', 'holdout AUC after', 'CV error at the tuned k', 'SE of the CV error']
        CMP.add_all(sec, ['knn %s' % n for n in names], vals, p)
        CMP.print_section(sec)
    return tuned


# ==============================================================================================================
# PART C.  REGRESSION REGULARIZATION (College Scorecard; Part 4)
# ==============================================================================================================
REG_LAMBDA_MODELS = ('poly1', 'poly2', 'poly3', 'poly4', 'multi')   # the models with coefficients
REG_KNOTS = [5, 4, 3, 2, 1]                  # spline: interior knots, listed from most to fewest (last = simplest)
REG_DEPTHS = [8, 7, 6, 5, 4, 3, 2, 1]        # tree: depths, from deepest to shallowest (last = simplest)
REG_LABEL = {'poly1': 'Polynomial, degree 1', 'poly2': 'Polynomial, degree 2', 'poly3': 'Polynomial, degree 3', 'poly4': 'Polynomial, degree 4',
             'spline': 'Natural cubic spline', 'multi': 'Nine-input linear', 'tree': 'Regression tree'}


def reg_base_columns(R, model, fit_rows, rows):
    """
    Stage 1.  The columns the model reads.  Polynomial of degree d: z, z^2, ..., z^d with z = (salary - mean) / sd and the
    mean / sd (population) of the FITTING rows.  Nine-input model: the 7 numeric inputs standardized the same way, then the
    4 indicator columns (0/1).
    """
    if model.startswith('poly'):
        mu, sd = R['x'][fit_rows].mean(), R['x'][fit_rows].std()
        z = (R['x'][rows] - mu) / sd
        return np.column_stack([z ** k for k in range(1, int(model[4:]) + 1)])
    mu, sd = R['num'][fit_rows].mean(0), R['num'][fit_rows].std(0)
    return np.column_stack([(R['num'][rows] - mu) / sd, R['dum'][rows]])


def reg_design(R, model, fit_rows, query_sets):
    """
    Stage 2.  Standardize EVERY stage-1 column (the powers of z and the indicators as well) with the fitting rows' mean and
    population sd.  Returns the standardized fitting matrix, one standardized matrix per query set, and the stage-2 mean and sd.
    """
    B = reg_base_columns(R, model, fit_rows, fit_rows)
    m, s = B.mean(0), B.std(0)
    return [(B - m) / s] + [(reg_base_columns(R, model, fit_rows, q) - m) / s for q in query_sets], m, s


def tune_reg_linear(R, model, pen):
    """Ridge or lasso for one of the five models with coefficients: grid, K-fold CV (RMSE), one-SE rule, holdout RMSE before and after."""
    y, train, hold, K = R['y'], R['train'], R['hold'], R['K']
    (Z, Zh), _, _ = reg_design(R, model, train, [hold])
    lmax, grid = lambda_grid(Z, y[train])                                      # grid from ALL training rows (same formula as Part 8)
    scale = float(y[train].std())                                              # earnings are in dollars: tolerances scale with their sd
    fold_err = np.zeros((K, len(grid)))
    for k, (fit_rows, val_rows) in enumerate(fold_splits(train, R['folds'], K)):
        (Zf, Zv), _, _ = reg_design(R, model, fit_rows, [val_rows])           # each fold re-standardizes with its own fitting rows
        for i, (a, b) in enumerate(fit_path('lpm', Zf, y[fit_rows], grid, pen, scale)):
            fold_err[k, i] = rmse(y[val_rows], a + Zv @ b)
    cv, se = fold_err.mean(0), fold_err.std(0, ddof=1) / math.sqrt(K)
    i_min, i_1se = one_se_rule(cv, se)
    full = fit_path('lpm', Z, y[train], grid, pen, scale)                      # all training rows, every lambda
    hold_err = [rmse(y[hold], a + Zh @ b) for a, b in full]
    return dict(lmax=lmax, grid=grid, i_min=i_min, i_1se=i_1se, cv=cv, se=se, before=hold_err[0], after=hold_err[i_1se], fit0=full[0])


def tune_reg_flex(R, kind):
    """Spline (interior knots 5 ... 1) or tree (depth 8 ... 1): K-fold CV (RMSE), one-SE rule (fewest knots / shallowest tree)."""
    y, train, hold, K = R['y'], R['train'], R['hold'], R['K']
    settings = REG_KNOTS if kind == 'spline' else REG_DEPTHS
    fit = (lambda rows, v: R['fit_spline'](rows, v)) if kind == 'spline' else (lambda rows, v: R['fit_tree'](rows, v, TREE_MIN_LEAF))
    hold_err = [rmse(y[hold], fit(train, v)[0](hold)) for v in settings]
    fold_err = np.array([[rmse(y[val], fit(rows, v)[0](val)) for v in settings] for rows, val in fold_splits(train, R['folds'], K)])
    cv, se = fold_err.mean(0), fold_err.std(0, ddof=1) / math.sqrt(K)
    i_min, i_1se = one_se_rule(cv, se)
    i_before = settings.index(INTERIOR_KNOTS if kind == 'spline' else TREE_DEPTH)
    return dict(settings=settings, i_min=i_min, i_1se=i_1se, cv=cv, se=se, before=hold_err[i_before], after=hold_err[i_1se])


def regression_regularization(R):
    out = {}
    for pen in ('ridge', 'lasso'):
        sec = 'REGRESSION REGULARIZATION TABLE, %s penalty (Part 4)' % pen.upper()
        page = PAGE_REG_TUNE[pen]
        for model in ('poly1', 'poly2', 'poly3', 'poly4', 'spline', 'multi', 'tree'):
            t0 = time.time()
            if model in REG_LAMBDA_MODELS:
                r = tune_reg_linear(R, model, pen)
                vals = [r['lmax'], r['grid'][r['i_1se']], r['i_1se'], r['grid'][r['i_min']], r['i_min'], r['before'], r['after'], r['cv'][r['i_1se']], r['se'][r['i_1se']]]
                names = ['lambda_max', 'tuned lambda (one SE)', 'tuned step (0 = lambda 0)', 'lowest-CV lambda', 'lowest-CV step', 'holdout RMSE before (lambda 0)',
                         'holdout RMSE after', 'CV RMSE at the tuned lambda', 'SE of the CV RMSE']
            else:
                r = tune_reg_flex(R, model)
                unit = 'knots' if model == 'spline' else 'depth'
                vals = [r['settings'][r['i_1se']], r['settings'][r['i_min']], r['before'], r['after'], r['cv'][r['i_1se']], r['se'][r['i_1se']]]
                names = ['tuned %s (one SE)' % unit, 'lowest-CV %s' % unit, 'holdout RMSE before (%s)' % ('3 knots' if model == 'spline' else 'depth 3'), 'holdout RMSE after',
                         'CV RMSE at the tuned setting', 'SE of the CV RMSE']
            CMP.add_all(sec, ['%s %s' % (model, n) for n in names], vals, page[model])
            out[(pen, model)] = r
            print('  %s %s done in %.1f s' % (pen, model, time.time() - t0), file=sys.stderr)
        CMP.print_section(sec)
    return out


# ==============================================================================================================
# ACCEPTANCE TEST 4.  Every regularized model at lambda = 0 must equal its unregularized benchmark fit.
# ==============================================================================================================
def back_to_benchmark(a, b, Zbase_fit):
    """
    The regularized code fits z-scored columns (Z - m) / s of the benchmark's own columns.  Undo that:
    a + sum b_j (c_j - m_j) / s_j  =  (a - sum b_j m_j / s_j) + sum (b_j / s_j) c_j.   Returns (intercept, slopes) on the benchmark's columns.
    """
    m, s = Zbase_fit.mean(0), Zbase_fit.std(0)
    return a - np.sum(b * m / s), b / s


def acceptance_test_4(R, reg_tuned, clf_tuned, C, clf_bench):
    sec = 'ACCEPTANCE TEST 4: coefficients at lambda = 0 (column "this script") against the unregularized benchmark (column "page")'
    print()
    print('Acceptance test 4.  For each regularized model and each penalty: the coefficients of the lambda = 0 fit of the regularization code,')
    print('converted back to the parameterization of Part 3 (regression) or Part 6 (classification), against the unregularized benchmark fit')
    print('computed in this same script.  In the table below, "this script" is the lambda = 0 coefficient and "page" holds the benchmark coefficient.')
    train = R['train']
    for pen in ('ridge', 'lasso'):
        for model in REG_LAMBDA_MODELS:                                        # regression: benchmark = Part 3 least squares
            Zb = reg_base_columns(R, model, train, train)
            a, b = back_to_benchmark(reg_tuned[(pen, model)]['fit0'][0], reg_tuned[(pen, model)]['fit0'][1], Zb)
            bench = R['full'][model]['beta']                                   # intercept, then slopes (poly: on z^k; multi: per standardized unit / 0-1)
            names = ['intercept'] + (['slope on z' if k == 1 else 'slope on z^%d' % k for k in range(1, int(model[4:]) + 1)] if model.startswith('poly') else R['num_names'] + R['dum_names'])
            CMP.add_all(sec, ['regression %s | %s | %s' % (pen, model, n) for n in names], np.concatenate([[a], b]), bench)
        mu, sd, _ = standardize(C.X, C.train)
        Zb = benchmark_design(C, C.train, mu, sd)                              # the Part 6 columns: 6 numeric standardized, 8 indicators 0/1
        for model in ('lpm', 'logit', 'probit'):                               # classification: benchmark = Part 6 fit
            a0, b0 = clf_tuned[(pen, model)]['fit0']
            a, b = back_to_benchmark(a0, b0, Zb)
            ab, bb = clf_bench[model]['info'][:2]
            CMP.add_all(sec, ['classification %s | %s | %s' % (pen, model, n) for n in ['intercept'] + C.names], np.concatenate([[a], b]), np.concatenate([[ab], bb]))
    CMP.print_section(sec)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('FILES NEEDED')[0])
    ap.add_argument('--data', default='.', help='folder holding the four CSV files exported by the page')
    ap.add_argument('--csv', default='comparison_python.csv', help='where to save the full comparison table')
    args = ap.parse_args()
    R = regression_benchmark(args.data)
    C = Clf(args.data)
    clf_bench = classification_benchmark(C)
    clf_tuned = regularization_tables(C)
    reg_tuned = regression_regularization(R)
    acceptance_test_4(R, reg_tuned, clf_tuned, C, clf_bench)
    n_bad = CMP.summary()
    pd.DataFrame(CMP.rows, columns=['section', 'quantity', 'this_script', 'page', 'agrees_3_digits']).to_csv(args.csv, index=False)
    print('Full table saved to', args.csv)
    sys.exit(1 if n_bad else 0)


if __name__ == '__main__':
    main()
