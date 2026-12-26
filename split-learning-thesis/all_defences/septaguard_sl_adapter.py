import os

from all_defences.triguard_v2_adapter import TriGuardV2Adapter
from all_defences.triguard_frozen_adapter import E, Config


class SeptaGuardSLAdapter(TriGuardV2Adapter):

    name = 'septaguard_sl'
    stage_text = ('training + inference: SeptaGuard-SL, seven components - frozen pretrained client, secret-shared '
                  'smashed data, secret-shared server weights, SafeSplit per-round averaging with rollback, private '
                  'top, Februus F2, and SELENA (Split-AI sub-models and self-distillation plus an output step) as the '
                  'membership defence')

    def __init__(self, share_mode='full_ring', num_clients=3, private_top=4, server_seeds=(0,),
                 selena_total_models=25, selena_excluded_per_member=10, selena_sub_epochs=50,
                 selena_distill_epochs=100, selena_mixup_alpha=0.0, output_step='score_replacement',
                 seed=0, out_dir=None):
        super().__init__(share_mode=share_mode, num_clients=num_clients, private_top=private_top,
                         server_seeds=server_seeds, out_dir=out_dir)
        self.selena_total_models = int(selena_total_models)
        self.selena_excluded_per_member = int(selena_excluded_per_member)
        self.selena_sub_epochs = int(selena_sub_epochs)
        self.selena_distill_epochs = int(selena_distill_epochs)
        self.selena_mixup_alpha = float(selena_mixup_alpha)
        self.output_step = output_step
        self.seed = int(seed)

    def tag(self):
        return f"septaguard_sl_{self.share_mode}_{self.output_step}"

    def custom_attack(self, key, ctx):
        if key == 'membership':
            self._restore_build_client()
            return self._membership_selena(ctx)
        return super().custom_attack(key, ctx)

    def _membership_selena(self, ctx):
        import selena_output_defense as selena

        settings = ctx['S']
        distill_epochs = self.selena_distill_epochs or settings['sl_epochs'] or Config.EPOCHS
        target_train = selena.make_selena_train_fn(ctx['raw'], total_models=self.selena_total_models,
                                                   excluded_per_member=self.selena_excluded_per_member,
                                                   sub_epochs=self.selena_sub_epochs, frozen_client=True,
                                                   mixup_alpha=self.selena_mixup_alpha)
        posterior_fn = selena.predict_fn_for(self.output_step, Config.DATASET, self.seed)
        cache_dir = os.path.join(self.out_dir, 'selena_membership_models',
                                 f"{Config.MODEL_NAME.lower()}_cut{Config.CUT_LAYER}_{Config.DATASET}"
                                 f"_K{self.selena_total_models}_L{self.selena_excluded_per_member}"
                                 f"_sub{self.selena_sub_epochs}_distill{distill_epochs}"
                                 f"_mix{self.selena_mixup_alpha:g}_seed{self.seed}")
        attack = selena.ModelCacheShokri(Config.MODEL_NAME, Config.CUT_LAYER, Config.DATASET, ctx['raw'],
                                         ctx['device'], target_size=settings['mia_target'],
                                         num_shadows=settings['mia_shadows'], epochs=distill_epochs,
                                         train_fn=target_train, predict_fn=posterior_fn, seed=self.seed,
                                         tag=f"{self.tag()}_trainpath", model_cache_dir=cache_dir)
        result = attack.run()
        gap = result.get('generalization_gap')
        gap_text = f"{gap:.2f}" if gap is not None else "n/a"
        note = (f"SELENA K{self.selena_total_models} L{self.selena_excluded_per_member} sub-epochs "
                f"{self.selena_sub_epochs} mixup {self.selena_mixup_alpha:g}, distillation {distill_epochs} epochs | "
                f"output step {self.output_step} | {settings['mia_shadows']} shadow models | gap {gap_text} | "
                f"attack acc {result['mia_accuracy']:.1f}% | frozen target client | {E.TRAIN_PATH_NOTE}")
        return self._row('membership', result['mia_auc'], result['target_train_acc'], note)