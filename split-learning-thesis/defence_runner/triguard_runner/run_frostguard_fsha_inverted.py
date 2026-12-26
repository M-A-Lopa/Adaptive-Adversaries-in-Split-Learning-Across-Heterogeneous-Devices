import argparse
import csv
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import run_frostguard_multiclient as R

R.OUT_NAME = 'frostguard_fsha_inverted'
E, Config = R.E, R.Config
MIXED = ['--client-cuts', '1', '2', '2', '3', '4', '--private-top', '3', '--min-shared', '0', '--server-init', 'public']
SETUPS = [
    ('homogeneous', 'CIFAR10', 'KAGN', ['--cuts', '1', '--private-top', '4']),
    ('homogeneous', 'CIFAR10', 'PyramidCNN', ['--cuts', '2', '3', '--private-top', '4']),
    ('homogeneous', 'MNIST', 'PyramidCNN', ['--cuts', '1', '--private-top', '4']),
    ('heterogeneous', 'CIFAR10', 'KAGN', MIXED + ['--victims', '0']),
    ('heterogeneous', 'CIFAR10', 'PyramidCNN', MIXED + ['--victims', '1', '3']),
    ('heterogeneous', 'MNIST', 'PyramidCNN', MIXED + ['--victims', '0'])]
FIELDS = ['setup', 'dataset', 'model', 'client', 'cut_layer', 'floor', 'ssim_undefended', 'ssim_inverted_undefended',
          'ssim_frostguard', 'ssim_inverted_frostguard', 'psnr_undefended', 'psnr_inverted_undefended',
          'psnr_frostguard', 'psnr_inverted_frostguard', 'best_undefended', 'best_frostguard', 'leakage_score',
          'verdict', 'reason']
found = {}
original_step = R.attack_step
rows = {}


def picture(original, reconstructed, path):
    n = min(8, len(original))
    fig, axes = plt.subplots(3, n, figsize=(2 * n, 6.5), squeeze=False)
    sets = (('Original', original), ('FSHA output', reconstructed), ('Colours inverted', 1 - reconstructed))
    for line, (title, images) in zip(axes, sets):
        for ax, image in zip(line, images[:n]):
            image = image.permute(1, 2, 0).numpy()
            ax.imshow(image.squeeze(2) if image.shape[2] == 1 else image, cmap='gray', vmin=0, vmax=1)
            ax.axis('off')
        line[0].set_title(title, fontsize=11, loc='left')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


class InvertedFSHA(E.FS.FSHAAttack):

    def _save_visualization(self, originals, reconstructed, tag='result'):
        pass

    def reconstruct(self, test_loader, num_images=32, tag=None):
        batches, seen = [], 0
        for images, labels in test_loader:
            batches.append((images, labels))
            seen += len(images)
            if seen >= num_images:
                break
        outputs = []
        hook = self.decoder.register_forward_hook(lambda module, inputs, output: outputs.append(output.detach().cpu()))
        try:
            summary = super().reconstruct(batches, num_images=num_images, tag=tag)
        finally:
            hook.remove()
        reconstructed = torch.cat(outputs).clamp(0, 1)
        original = E.FS.denormalize(torch.cat([images for images, _ in batches])[:num_images], self.dataset).cpu()
        ssim, inverted, psnr = [], [], []
        for a, b in zip(original, reconstructed):
            ssim.append(E.FS.compute_ssim(a, b))
            inverted.append(E.FS.compute_ssim(a, 1 - b))
            psnr.append(E.FS.compute_psnr(a, 1 - b))
        if abs(float(np.mean(ssim)) - summary['ssim']) > 1e-4:
            raise ValueError('the two SSIM calculations do not agree')
        found.update(inverted_value=float(np.mean(inverted)), inverted_psnr=float(np.mean(psnr)),
                     images=len(ssim), ssim_per_image=ssim, inverted_ssim_per_image=inverted)
        print(f"  SSIM with inverted colours : {found['inverted_value']:.4f}", flush=True)
        picture(original, reconstructed, os.path.join(Config.RESULTS_DIR, 'fsha_recon.png'))
        torch.save({'original': original, 'reconstructed': reconstructed},
                   os.path.join(Config.RESULTS_DIR, 'fsha_images.pt'))
        return summary


def attack(ctx, defended, system):
    found.clear()
    result = R.atk_fsha(ctx, defended, system)
    result.update(found)
    return result


def step(ctx, mode, name, folder, get_system, redo):
    args = ctx['args']
    target = os.path.join(folder, R.result_file(args, name, ctx['victim_id']))
    if args.client_cuts and ctx['victim_id'] == 0 and not os.path.exists(target):
        same = argparse.Namespace(**dict(vars(args), client_cuts=None, victims=None, private_top='4', min_shared=1,
                                         server_init='random'))
        source = R.out_dir(same, mode, Config.DATASET, Config.MODEL_NAME, Config.CUT_LAYER)
        saved = R.load_json(os.path.join(source, 'attack_fsha.json'))
        if saved and 'error' not in saved:
            os.makedirs(os.path.join(folder, 'images'), exist_ok=True)
            shutil.copyfile(os.path.join(source, 'images', 'fsha.png'), os.path.join(folder, 'images', 'fsha_victim0.png'))
            R.save_json(target, dict(saved, note=saved['note'] + ' | same run as homogeneous client 0'))
            print(f'  {mode} client 0 is the same computation as in the homogeneous run: result copied', flush=True)
    return original_step(ctx, mode, name, folder, get_system, redo)


def best(result):
    return max(result['value'], result['inverted_value'])


def record(setup, args, dataset, model):
    cuts = args.client_cuts or [args.cuts[0]] * args.clients
    for victim in R.victims_of(args):
        cut = cuts[victim]
        for one in ([cut] if args.client_cuts else args.cuts):
            R.CC.set_config(dataset, model, one)
            first = args.cuts[0] if args.client_cuts else one
            und, dfd = (R.load_json(os.path.join(R.out_dir(args, m, dataset, model, first),
                                                 R.result_file(args, 'fsha', victim))) for m in R.MODES)
            if not und or 'error' in und:
                continue
            floor = R.floor_of('fsha', und)
            row = dict(setup=setup, dataset=dataset, model=model, client=victim,
                       cut_layer=one, floor=floor, ssim_undefended=und['value'],
                       ssim_inverted_undefended=und['inverted_value'], psnr_undefended=und['psnr'],
                       psnr_inverted_undefended=und['inverted_psnr'], best_undefended=best(und))
            if dfd and 'error' not in dfd:
                row.update(ssim_frostguard=dfd['value'], ssim_inverted_frostguard=dfd['inverted_value'],
                           psnr_frostguard=dfd['psnr'], psnr_inverted_frostguard=dfd['inverted_psnr'],
                           best_frostguard=best(dfd))
                if best(und) - floor >= float(E.baseline('fsha')['min_gap']):
                    verdict, reason, leakage = E.judge(E.ATTACK_INFO['fsha'][1], best(und), floor, best(dfd))
                    row.update(verdict=verdict, reason=reason, leakage_score=leakage)
                else:
                    row.update(verdict=E.NOT_APPLICABLE, reason='SSIM below the limit without the defense, normal and inverted')
            rows[(setup, dataset, model, victim, one)] = row
    return []


def save_summary(quick):
    folder = os.path.join(R.ROOT, R.ORIG_RESULTS, R.OUT_NAME)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, 'summary_quick.csv' if quick else 'summary.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    print(f"\n{'dataset':<9}{'model':<11}{'setup':<15}{'cut':<5}{'undefended':>11}{'inverted':>10}{'FrostGuard':>12}{'inverted':>10}  verdict")
    for r in rows.values():
        values = [r.get(k) for k in ('ssim_undefended', 'ssim_inverted_undefended', 'ssim_frostguard',
                                     'ssim_inverted_frostguard')]
        a, b, c, d = ('-' if v is None else f'{v:.4f}' for v in values)
        print(f"{r['dataset']:<9}{r['model']:<11}{r['setup']:<15}{r['cut_layer']:<5}{a:>11}{b:>10}{c:>12}{d:>10}  {r.get('verdict', 'PENDING')}")
    print(f"  saved in {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    own = parser.parse_args()
    E.FS.FSHAAttack = InvertedFSHA
    R.RUN['fsha'] = attack
    R.attack_step = step
    original_works = R.works
    R.works = lambda name, result: name == 'fsha' or original_works(name, result)
    R.print_rows = lambda _: None
    for setup, dataset, model, flags in SETUPS:
        R.write_rows = lambda args, data, name, cut, setup=setup: record(setup, args, data, name)
        sys.argv = [sys.argv[0], '--datasets', dataset, '--models', model, '--attacks', 'fsha', '--baselines', 'all',
                    '--mode', 'both'] + flags + (['--quick'] if own.quick else [])
        R.main()
        save_summary(own.quick)


if __name__ == '__main__':
    main()
