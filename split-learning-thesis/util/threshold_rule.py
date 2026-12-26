import math

SUCCESS_MARGIN = 0.05
LENIENT_MARGIN = 0.10
MIN_GAP = {'ssim': 0.10, 'auc': 0.10, 'label_acc': 0.10, 'asr': 20.0}

ATTACK_METRICS = {
    'whitebox': ('ssim', ('summary', 'ssim'), ('recon', 'ssim')),
    'ae_decoder': ('ssim', ('summary', 'ssim'), ('recon', 'ssim')),
    'fsha': ('ssim', ('summary', 'ssim'), ('recon', 'ssim')),
    'fora': ('ssim', ('summary', 'ssim'), ('recon', 'ssim')),
    'label_leakage': ('auc', ('summary', 'leak_auc_q95'), ('label_leakage', 'leak_auc_q95')),
    'similarity_label': ('label_acc', ('summary', 'cluster_accuracy'), ('similarity_label', 'cluster_accuracy')),
    'backdoor_client': ('asr', ('summary', 'asr'), ('backdoor', 'client')),
    'backdoor_server': ('asr', ('summary', 'asr'), ('backdoor', 'server_tajalli')),
    'backdoor_sfi': ('asr', ('summary', 'asr'), ('backdoor', 'sfi')),
}


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else f


def leakage_score(value, floor, ceiling):
    value, floor, ceiling = _num(value), _num(floor), _num(ceiling)
    if value is None or floor is None or ceiling is None or ceiling - floor <= 0:
        return None
    return (value - floor) / (ceiling - floor)


def verdict(score):
    if score is None:
        return 'n/a'
    if score <= SUCCESS_MARGIN:
        return 'defended'
    if score <= LENIENT_MARGIN:
        return 'defended (lenient)'
    return 'leaks'


def attack_valid(ceiling, floor, kind):
    ceiling, floor = _num(ceiling), _num(floor)
    if ceiling is None or floor is None:
        return None
    return (ceiling - floor) >= MIN_GAP[kind]
