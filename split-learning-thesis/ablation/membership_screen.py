# Metric-based membership attacks (correctness, confidence, entropy, modified entropy) ported from
# "Systematic Evaluation of Privacy Risks of Machine Learning Models" (Song, Mittal, USENIX Security 2021)
# https://github.com/inspire-group/membership-inference-evaluation (commit daa4b0c), membership_inference_attacks.py
# MIT License, Copyright (c) 2021 Liwei Song
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# Changes: the per-class thresholds learned from shadow models are replaced by the threshold-free AUC on the target's
# own members and non-members (no shadow models), which is at least as strong as any single threshold.

import numpy as np
from sklearn.metrics import roc_auc_score

METRIC_NAMES = ['correctness', 'confidence', 'entropy', 'modified_entropy']


def log_value(probs, small_value=1e-30):
    return -np.log(np.maximum(probs, small_value))


def entropy_score(probs):
    return np.sum(np.multiply(probs, log_value(probs)), axis=1)


def modified_entropy_score(probs, true_labels):
    log_probs = log_value(probs)
    reverse_probs = 1 - probs
    log_reverse_probs = log_value(reverse_probs)
    modified_probs = np.copy(probs)
    modified_probs[range(true_labels.size), true_labels] = reverse_probs[range(true_labels.size), true_labels]
    modified_log_probs = np.copy(log_reverse_probs)
    modified_log_probs[range(true_labels.size), true_labels] = log_probs[range(true_labels.size), true_labels]
    return np.sum(np.multiply(modified_probs, modified_log_probs), axis=1)


def member_scores(probs, labels):
    probs = probs.astype(np.float64)
    labels = labels.astype(np.int64)
    return {'correctness': (np.argmax(probs, axis=1) == labels).astype(np.float64),
            'confidence': probs[np.arange(labels.size), labels],
            'entropy': -entropy_score(probs),
            'modified_entropy': -modified_entropy_score(probs, labels)}


def tpr_at_fpr(truth, scores, fpr_limit):
    member_values, nonmember_values = scores[truth == 1], scores[truth == 0]
    threshold = np.quantile(nonmember_values, 1 - fpr_limit)
    return float(np.mean(member_values > threshold))


def metric_attacks(member_probs, member_labels, nonmember_probs, nonmember_labels):
    member_metric = member_scores(member_probs, member_labels)
    nonmember_metric = member_scores(nonmember_probs, nonmember_labels)
    truth = np.concatenate([np.ones(len(member_labels)), np.zeros(len(nonmember_labels))])
    results = {}
    for name in METRIC_NAMES:
        scores = np.concatenate([member_metric[name], nonmember_metric[name]])
        results[f'{name}_auc'] = float(roc_auc_score(truth, scores))
        results[f'{name}_tpr_at_1fpr'] = 100.0 * tpr_at_fpr(truth, scores, 0.01) if name != 'correctness' else None
    member_accuracy = float(member_metric['correctness'].mean())
    nonmember_accuracy = float(nonmember_metric['correctness'].mean())
    results['correctness_attack_acc'] = 100.0 * 0.5 * (member_accuracy + 1 - nonmember_accuracy)
    best_name = max(METRIC_NAMES, key=lambda name: results[f'{name}_auc'])
    results['best_metric'] = best_name
    results['best_auc'] = results[f'{best_name}_auc']
    return results
