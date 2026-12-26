import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.exists(os.path.join(ROOT, 'config.py')) and os.path.dirname(ROOT) != ROOT:
    ROOT = os.path.dirname(ROOT)
VALID_CSV = os.path.join(ROOT, 'util', 'valid_configs.csv')

ATTACK_CATEGORY = {
    'whitebox': 'reconstruction',
    'ae_decoder': 'reconstruction',
    'fsha': 'reconstruction',
    'fora': 'reconstruction',
    'label_leakage': 'label_inference',
    'similarity_label': 'label_inference',
    'backdoor_client': 'backdoor_client',
    'backdoor_server': 'backdoor_server',
    'pcat': 'model_stealing',
    'property_inference': 'property',
    'membership': 'membership',
}

ALL_ATTACKS = ['whitebox', 'ae_decoder', 'fsha', 'fora', 'label_leakage', 'similarity_label',
               'backdoor_client', 'backdoor_server', 'pcat', 'property_inference', 'membership']

DEFENCES = ['label_protection', 'protoguard', 'r3elu', 'ressfl', 'splitfss', 'splitml',
            'pgsl', 'pham_dpsl', 'splitguard', 'safesplit', 'securesplit', 'zorro', 'triguard']

DEFENCE_TARGETS = {d: list(ALL_ATTACKS) for d in DEFENCES}


def load_valid_configs(path=VALID_CSV):
    df = pd.read_csv(path)
    valid = set()
    for _, r in df.iterrows():
        if bool(r['valid']):
            valid.add((r['attack'], r['dataset'], r['model'], int(r['cut'])))
    return valid


def plan_for(defence, datasets=None, models=None, cuts=None, valid=None):
    valid = load_valid_configs() if valid is None else valid
    attacks = DEFENCE_TARGETS.get(defence)
    if attacks is None:
        raise ValueError(f"unknown defence '{defence}'; known: {sorted(DEFENCE_TARGETS)}")
    plan = []
    for (a, ds, m, c) in sorted(valid):
        if a not in attacks:
            continue
        if datasets and ds not in datasets:
            continue
        if models and m not in models:
            continue
        if cuts and c not in cuts:
            continue
        plan.append({'attack': a, 'dataset': ds, 'model': m, 'cut': c,
                     'category': ATTACK_CATEGORY[a]})
    return plan