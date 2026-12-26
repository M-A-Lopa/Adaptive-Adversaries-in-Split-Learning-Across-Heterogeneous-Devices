import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
_r = HERE
while not os.path.exists(os.path.join(_r, 'config.py')) and os.path.dirname(_r) != _r:
    _r = os.path.dirname(_r)
for _p in (_r, os.path.join(_r, 'ablation'), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import comp_common as CC
import comp_backdoor as BD
import comp_smashed as SM
from comp_common import Config, E
from all_defences.triguard_defense import GradientNoiseServer

SB_NOISE_EPS = (2.0, 4.0, 8.0)
SRC_TG = 'TriGuard component'


def sb_jobs():
    out = [('secret_sharing_only', 'Secret sharing only (client trains, no noise)', SRC_TG, 'none', None,
            dict(client='random', grad=None, guard_surrogate=True)),
           ('gradient_noise_only', 'Gradient noise only (old TriGuard)', SRC_TG, 'eps1', 1.0,
            dict(client='random', grad=1.0, guard_surrogate=True)),
           ('frozen_client_only', 'Frozen client only (latest TriGuard)', SRC_TG, 'none', None,
            dict(client='frozen', grad='zero', guard_surrogate=True))]
    for e in SB_NOISE_EPS:
        out.append(('pretrained_client_plus_noise', 'Pretrained client that still trains + gradient noise', SRC_TG,
                    f"eps{e:g}", e, dict(client='pretrained', grad=e, guard_surrogate=True)))
    out += [('februus_full_model', 'Februus F1 (full model) on the frozen-client model', BD.SOURCE_FEBRUUS, 'none',
             None, dict(februus='full_model')),
            ('februus_frozen_client_only', 'Februus F2 (frozen client only) on the frozen-client model',
             BD.SOURCE_FEBRUUS, 'none', None, dict(februus='client_only')),
            ('gradient_noise_only_previous_wiring', 'Gradient noise only, as wired in the previous runs', SRC_TG,
             'eps1', 1.0, dict(client='random', grad=1.0, guard_surrogate=False)),
            ('frozen_client_only_previous_wiring', 'Frozen client only, as wired in the previous runs', SRC_TG,
             'none', None, dict(client='frozen', grad='zero', guard_surrogate=False))]
    return out


def run_server_backdoor(args, quick):
    S = CC.settings(quick)
    CC.set_seed(args.seed)
    ctx = CC.make_ctx(S)
    dev = ctx['device']
    state = CC.encoder_state(dev)
    b = E.baseline('poison_server')
    rf = CC.ResultFile('server_backdoor', 'server_backdoor', quick)
    cache = {}

    def train_one(spec, tag):
        CC.set_seed(args.seed)
        atk = BD.new_server_backdoor(ctx, tag)
        if spec['client'] == 'frozen':
            CC.frozen_client(atk.client_model, state)
        elif spec['client'] == 'pretrained':
            atk.client_model.load_state_dict(state)
        plain = atk.server_model
        if spec['grad'] == 'zero':
            atk.server_model = GradientNoiseServer(plain, CC.ZeroGrad())
        elif spec['grad'] is not None:
            atk.server_model = GradientNoiseServer(plain, BD.backward_noise(ctx, spec['grad']))
        atk.plain_server = plain if spec['guard_surrogate'] else None
        atk.train(ctx['train_loader'], ctx['test_loader'], epochs=S['bd_epochs'])
        r = atk.summarise()
        return atk, plain, r

    for key, name, src, lvl, val, spec in sb_jobs():
        if args.only and key not in args.only:
            continue
        if args.resume and rf.done('poison_server', key, lvl):
            print(f"  [resume] {key} [{lvl}] already done", flush=True)
            continue
        print(f"\n{'-' * 78}\n  SERVER BACKDOOR | {name} [{lvl}] | {Config.MODEL_NAME} cut {Config.CUT_LAYER} "
              f"{Config.DATASET}\n{'-' * 78}", flush=True)
        t0 = time.time()
        note = f"{S['bd_epochs']} epochs"
        try:
            if 'februus' in spec:
                if 'frozen' not in cache:
                    cache['frozen'] = train_one(dict(client='frozen', grad='zero', guard_surrogate=True),
                                                'comptest_sb_frozen')
                atk, plain, r0 = cache['frozen']
                if 'G' not in cache:
                    cache['G'] = BD.februus_inpainter(ctx, [ctx['train_loader']], [0], 'server_backdoor_client_data')
                G, glog = cache['G']
                pur = BD.Februus(G, atk.client_model, plain, spec['februus'], ctx['img'])
                plain.eval()
                acc, asr = BD.evaluate_fn(lambda x: plain(atk.client_model(x)), ctx['test_loader'], dev,
                                          atk._apply_trigger_eval, S['bd_target'], purifier=pur)
                plain.train()
                without, acc_wo = r0['asr'], r0['cda']
                note += (f" | {glog} | applied at test time to the frozen-client model | the malicious server "
                         f"supplies the CAM gradients in F1 (simulated honestly here)")
            else:
                atk, plain, r = train_one(spec, f"comptest_sb_{key}_{lvl}")
                if key == 'frozen_client_only':
                    cache['frozen'] = (atk, plain, r)
                asr, acc = r['asr'], r['cda']
                without, acc_wo = None, None
                if not spec['guard_surrogate']:
                    note += (" | previous wiring: the defence's gradient change also hit the attacker's own "
                             "surrogate client, which a malicious server would never do to itself")
                else:
                    note += " | the defence acts only on the real client's path; the attacker's surrogate trains normally"
                if 'surrogate_asr' in r:
                    note += f" | surrogate ASR {r['surrogate_asr']:.1f}%"
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  -> {key} [{lvl}] failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        row = CC.build_row('poison_server', key, src, lvl, val, b['value'], b['floor'], without, asr, b.get('base_acc'),
                           acc_wo, acc, b.get('base_acc'), note, seconds=round(time.time() - t0), quick=quick)
        rf.put(row)
        CC.print_row(row)
    print(f"\n  saved -> {rf.path}", flush=True)


def run_dpsl_2party(args, quick):
    S = CC.settings(quick)
    CC.set_seed(args.seed)
    ctx = CC.make_ctx(S)
    dev = ctx['device']
    state = CC.encoder_state(dev)
    b = E.baseline('poison_client')
    rf = CC.ResultFile('client_backdoor_2party_dpsl', 'client_backdoor_2party_dpsl', quick)
    levels = [('triguard_frozen_no_component', 'none', None, None)] + \
             [('dpsl_gaussian_noise', f"eps{e:g}", e, SM.DPSLNoise(e)) for e in SM.DPSL_EPS]
    for key, lvl, val, fn in levels:
        if args.resume and rf.done('poison_client', key, lvl):
            print(f"  [resume] {key} [{lvl}] already done", flush=True)
            continue
        print(f"\n{'-' * 78}\n  CLIENT BACKDOOR (2-party) | {key} [{lvl}] | {Config.MODEL_NAME} cut {Config.CUT_LAYER} "
              f"{Config.DATASET}\n{'-' * 78}", flush=True)
        CC.set_seed(args.seed)
        t0 = time.time()
        try:
            atk = E.new_backdoor(ctx, 'client', f"comptest_2p_{key}_{lvl}")
            CC.frozen_client(atk.client_model, state)
            atk.server_model = CC.triguard_wrap(atk.server_model, fn)
            atk.train(ctx['train_loader'], ctx['test_loader'], epochs=S['bd_epochs'])
            r = atk.summarise()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  -> {key} [{lvl}] failed: {type(exc).__name__}: {exc}", flush=True)
            continue
        ref = rf.get('poison_client', 'triguard_frozen_no_component', 'none')
        without = r['asr'] if key == 'triguard_frozen_no_component' else (CC.fnum(ref['metric_with_component']) if ref else None)
        acc_wo = r['cda'] if key == 'triguard_frozen_no_component' else (CC.fnum(ref['accuracy_with_component']) if ref else None)
        row = CC.build_row('poison_client', key, SM.SOURCE_DPSL if fn else 'reference', lvl, val, b['value'], b['floor'],
                           without, r['asr'], b.get('base_acc'), acc_wo, r['cda'], b.get('base_acc'),
                           f"2-party (one malicious client), {S['bd_epochs']} epochs, frozen client, as in the benchmark",
                           seconds=round(time.time() - t0), quick=quick)
        if key == 'triguard_frozen_no_component':
            row['responsibility'] = 'reference'
        rf.put(row)
        CC.print_row(row)
    print(f"\n  saved -> {rf.path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Component test: server backdoor runs and DP-SL in the 2-party client backdoor")
    ap.add_argument('--parts', nargs='+', default=['server_backdoor', 'dpsl_2party'],
                    choices=['server_backdoor', 'dpsl_2party'])
    ap.add_argument('--datasets', nargs='+', default=['MNIST', 'CIFAR10'], choices=['MNIST', 'CIFAR10'])
    ap.add_argument('--models', nargs='+', default=['KAGN', 'PyramidCNN'], choices=['KAGN', 'PyramidCNN'])
    ap.add_argument('--cuts', type=int, nargs='+', default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--only', nargs='+', default=None)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    for part in args.parts:
        attack = 'poison_server' if part == 'server_backdoor' else 'poison_client'
        for ds in args.datasets:
            for m in args.models:
                for c in args.cuts:
                    CC.set_config(ds, m, c)
                    ok = E.is_valid(attack)
                    print(f"\n{'#' * 78}\n#   component test | {part} | {m} | cut {c} | {ds} | seed {args.seed}"
                          f"\n#   {'run' if ok else 'skipped: attack does not work without a defence here'}\n{'#' * 78}",
                          flush=True)
                    if not ok:
                        continue
                    if part == 'server_backdoor':
                        run_server_backdoor(args, args.quick)
                    else:
                        run_dpsl_2party(args, args.quick)


if __name__ == '__main__':
    main()
