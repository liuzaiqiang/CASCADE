"""CPU-only tests for automatic inference config recovery."""
import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lib.polyp_model import add_polyp_model_args
from lib.test_config import parse_test_args


def parser_for(family):
    parser = argparse.ArgumentParser()
    if family == 'polyp':
        parser.add_argument('--pth_path', required=True)
        parser.add_argument('--testsize', type=int, default=352)
        parser.add_argument('--dataset_name', default='all')
        parser.add_argument('--polyp_protocol', default='paper')
        parser.add_argument('--paper_root')
        parser.add_argument('--data_root', default='/unused')
        add_polyp_model_args(parser)
    else:
        parser.add_argument('--checkpoint', required=True)
        for key, default in dict(img_size=224, num_classes=9, seed=2222,
                                 deterministic=1, n_skip=3, vit_patches_size=16,
                                 batch_size=24, max_epochs=150, z_spacing=10).items():
            parser.add_argument('--'+key, type=int, default=default)
        for key, default in dict(model_variant='PVT-CASCADE', vit_name='R50-ViT-B_16',
                                 volume_path='/unused', list_dir='/unused', root_dir='/unused',
                                 dataset='Synapse').items():
            parser.add_argument('--'+key, default=default)
        parser.add_argument('--smoke_test', action='store_true')
    return parser


class AutoConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.checkpoint = self.root / 'best.pth'
        self.checkpoint.write_bytes(b'fixture')
        self.config = self.root / 'config.json'

    def parse(self, family, cfg, cli=(), env=None):
        self.config.write_text(json.dumps(cfg), encoding='utf-8')
        flag = '--pth_path' if family == 'polyp' else '--checkpoint'
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return parse_test_args(parser_for(family), family,
                                   [flag, str(self.checkpoint), *cli], env or {})

    def volume(self, family, variant):
        return dict(model_variant=variant, img_size=256, num_classes=9 if family=='synapse' else 4,
                    seed=5678, deterministic=0, volume_path=str(self.root/'vol'),
                    list_dir=str(self.root/'lists'), dataset='Synapse', vit_name='R50-ViT-B_16',
                    n_skip=2, vit_patches_size=16, root_dir=str(self.root), z_spacing=7,
                    batch_size=12, max_epochs=200, _provenance={'phase':'train','family':family})

    def test_both_models_and_volume_families(self):
        for family in ('synapse','acdc'):
            for variant in ('PVT-CASCADE','TransCASCADE'):
                cfg = self.volume(family, variant)
                result = self.parse(family,cfg)
                self.assertEqual((result.model_variant,result.img_size,result.seed,result.n_skip),
                                 (variant,256,5678,2))
                self.assertEqual(result.volume_path,cfg['volume_path'])
                self.assertEqual(result.batch_size,12)
                if family=='acdc':
                    self.assertEqual(result.z_spacing,7)

    def test_conflicting_and_matching_values(self):
        cfg = self.volume('synapse','TransCASCADE')
        for cli, env in [(('--img_size','224'),{}),((),{'IMG_SIZE':'224'}),
                         ((),{'MODEL_VARIANT':'PVT-CASCADE'}),(('--seed=2222',),{}),
                         (('--n_skip','3'),{}),((),{'NUM_CLASSES':'4'})]:
            with self.assertRaises(SystemExit) as error:
                self.parse('synapse',cfg,cli,env)
            self.assertEqual(error.exception.code,2)
        result = self.parse('synapse',cfg,('--img_size=256',),{'MODEL_VARIANT':'TransCASCADE'})
        self.assertEqual(result.img_size,256)

    def test_missing_metadata_and_wrong_family(self):
        cfg = self.volume('synapse','PVT-CASCADE')
        del cfg['img_size']
        with self.assertRaises(SystemExit):
            self.parse('synapse',cfg)
        with self.assertRaises(SystemExit):
            self.parse('acdc',self.volume('synapse','PVT-CASCADE'))
        cfg = self.volume('synapse','TransCASCADE')
        cfg['smoke_test'] = True
        with self.assertRaises(SystemExit):
            self.parse('synapse',cfg)
        self.assertTrue(self.parse('synapse',cfg,('--smoke_test',)).smoke_test)

    def test_polyp_protocols(self):
        cfg = dict(img_size=320,seed=3407,dataset_name='ColonDB',polyp_protocol='internal',
                   train_path=str(self.root/'ColonDB'/'train'))
        opt = self.parse('polyp',cfg)
        self.assertEqual((opt.dataset_name,opt.testsize,opt.polyp_protocol,opt.data_root),
                         ('ColonDB',320,'internal',str(self.root)))
        with self.assertRaises(SystemExit):
            self.parse('polyp',cfg,env={'DATASET_NAME':'Kvasir'})
        cfg.update(polyp_protocol='paper',dataset_name='Kvasir_ClinicDB',paper_root=str(self.root))
        self.assertEqual(self.parse('polyp',cfg).dataset_name,'all')
        self.assertEqual(self.parse('polyp',cfg,env={'DATASET_NAME':'ColonDB'}).dataset_name,'ColonDB')
        with self.assertRaises(SystemExit):
            self.parse('polyp',cfg,env={'POLYP_PROTOCOL':'internal'})
        with self.assertRaises(SystemExit):
            self.parse('polyp',cfg,env={'MODEL_VARIANT':'TransCASCADE'})

    def test_colondb_transcascade_checkpoint_configuration(self):
        cfg = dict(model_variant='TransCASCADE', vit_name='R50-ViT-B_16', n_skip=3,
                   vit_patches_size=16, img_size=352, seed=3407, dataset_name='ColonDB',
                   polyp_protocol='internal', train_path=str(self.root / 'ColonDB' / 'train'))
        opt = self.parse('polyp', cfg, ('--model_variant', 'TransCASCADE'),
                         {'VIT_NAME': 'R50-ViT-B_16', 'IMG_SIZE': '352'})
        self.assertEqual((opt.model_variant, opt.vit_name, opt.n_skip, opt.vit_patches_size),
                         ('TransCASCADE', 'R50-ViT-B_16', 3, 16))
        with self.assertRaises(SystemExit):
            self.parse('polyp', cfg, ('--model_variant', 'PVT-CASCADE'))
        with self.assertRaises(SystemExit):
            self.parse('polyp', cfg, env={'VIT_PATCHES_SIZE': '32'})
        del cfg['vit_name']
        with self.assertRaises(SystemExit):
            self.parse('polyp', cfg)


if __name__ == '__main__':
    unittest.main()
