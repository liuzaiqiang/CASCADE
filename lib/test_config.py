"""Restore inference configuration from the selected checkpoint, never from training defaults."""
import json
import os
import sys
from pathlib import Path

from lib.polyp_model import POLYP_VARIANTS, PVT_VARIANT, TRANS_VARIANT
from lib.test_preflight import validate_checkpoint_file


def parse_test_args(parser, family, argv=None, environ=None):
    """Explicit CLI/environment values must match training; paper benchmark is selectable."""
    argv = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if environ is None else environ
    parser.allow_abbrev = False
    args = parser.parse_args(argv)
    options = {option: action.dest for action in parser._actions for option in action.option_strings}
    explicit = {options[token.split('=', 1)[0]] for token in argv
                if token.split('=', 1)[0] in options}
    checkpoint_key = 'pth_path' if family == 'polyp' else 'checkpoint'
    try:
        checkpoint = validate_checkpoint_file(getattr(args, checkpoint_key))
        config_path = checkpoint.parent / 'config.json'
        cfg = json.loads(config_path.read_text(encoding='utf-8'))
        if not isinstance(cfg, dict):
            raise ValueError('Training config must be a JSON object')
        prov = cfg.get('_provenance') or {}
        if prov.get('family') not in (None, family) or prov.get('phase') not in (None, 'train'):
            raise ValueError('Checkpoint training family/phase mismatch: expected ' + family)

        def require(key):
            if key not in cfg or cfg[key] is None or cfg[key] == '':
                raise ValueError('Missing training config field: ' + key)
            return cfg[key]

        def restore(dest, value, env_key=None, convert=str):
            expected = convert(value)
            if dest in explicit and convert(getattr(args, dest)) != expected:
                raise ValueError('Checkpoint config mismatch: --{}={} (training={})'.format(
                    dest, getattr(args, dest), expected))
            if env_key and env.get(env_key, '') != '' and convert(env[env_key]) != expected:
                raise ValueError('Checkpoint config mismatch: {}={} (training={})'.format(
                    env_key, env[env_key], expected))
            setattr(args, dest, expected)

        def resolved(value):
            return str(Path(value).expanduser().resolve())

        def selected(dest, env_key, default):
            cli = getattr(args, dest) if dest in explicit else None
            ext = env.get(env_key) or None
            if cli is not None and ext is not None and cli != ext:
                raise ValueError('Conflicting --{} and {}'.format(dest, env_key))
            return cli if cli is not None else ext if ext is not None else default

        setattr(args, checkpoint_key, str(checkpoint))
        if family in ('synapse', 'acdc'):
            variant = require('model_variant')
            if variant not in ('PVT-CASCADE', 'TransCASCADE'):
                raise ValueError('Unsupported checkpoint model_variant: ' + str(variant))
            restore('model_variant', variant, 'MODEL_VARIANT')
            restore('img_size', require('img_size'), 'IMG_SIZE', int)
            restore('num_classes', require('num_classes'), 'NUM_CLASSES', int)
            if args.num_classes != (9 if family == 'synapse' else 4):
                raise ValueError('Checkpoint class count does not match ' + family)
            restore('seed', require('seed'), 'SEED', int)
            restore('deterministic', require('deterministic'), 'DETERMINISTIC', int)
            restore('volume_path', require('volume_path'), 'VOLUME_PATH', resolved)
            restore('list_dir', require('list_dir'), 'LIST_DIR', resolved)
            # Both existing training entries record these fields, even for PVT.
            for key, env_key, convert in (
                ('vit_name', 'VIT_NAME', str), ('n_skip', 'N_SKIP', int),
                ('vit_patches_size', 'VIT_PATCHES_SIZE', int)):
                restore(key, require(key), env_key, convert)
            if family == 'synapse':
                restore('dataset', require('dataset'), 'DATASET_NAME')
                if args.dataset != 'Synapse':
                    raise ValueError('Checkpoint is not a Synapse experiment')
                if bool(cfg.get('smoke_test')) != args.smoke_test:
                    raise ValueError('Smoke checkpoint requires SMOKE_TEST=1; formal checkpoint requires SMOKE_TEST=0')
            else:
                restore('root_dir', require('root_dir'), 'ROOT_DIR', resolved)
                restore('z_spacing', require('z_spacing'), 'Z_SPACING', int)
            # Legacy training-only flags remain accepted for old commands but never drive inference.
            for key in ('batch_size', 'max_epochs', 'max_iterations', 'base_lr', 'lr'):
                if hasattr(args, key) and key in cfg:
                    setattr(args, key, cfg[key])
        elif family == 'polyp':
            variant = cfg.get('model_variant', PVT_VARIANT)
            if variant not in POLYP_VARIANTS:
                raise ValueError('Unsupported checkpoint model_variant: ' + str(variant))
            restore('model_variant', variant, 'MODEL_VARIANT')
            if variant == TRANS_VARIANT:
                restore('vit_name', require('vit_name'), 'VIT_NAME')
                restore('n_skip', require('n_skip'), 'N_SKIP', int)
                restore('vit_patches_size', require('vit_patches_size'), 'VIT_PATCHES_SIZE', int)
            restore('testsize', require('img_size'), 'IMG_SIZE', int)
            protocol = cfg.get('polyp_protocol', 'internal')
            if protocol not in ('paper', 'internal'):
                raise ValueError('Unknown training polyp protocol')
            restore('polyp_protocol', protocol, 'POLYP_PROTOCOL')
            restore('seed', require('seed'), 'SEED', int)
            train_name = require('dataset_name')
            if protocol == 'paper':
                if train_name != 'Kvasir_ClinicDB':
                    raise ValueError('Invalid paper training dataset')
                restore('paper_root', require('paper_root'), 'PAPER_POLYP_ROOT', resolved)
                args.dataset_name = selected('dataset_name', 'DATASET_NAME', 'all')
            else:
                restore('dataset_name', train_name, 'DATASET_NAME')
                train_path = Path(require('train_path')).expanduser().resolve()
                if train_path.name != 'train' or train_path.parent.name != train_name:
                    raise ValueError('Nonstandard internal train_path; cannot infer test root')
                restore('data_root', train_path.parent.parent, 'POLYP_ROOT', resolved)
        else:
            raise ValueError('Unknown test family: ' + family)
        print('TEST_CONFIG_AUTO: checkpoint={} family={} model={} img_size={} seed={}'.format(
            checkpoint, family, getattr(args, 'model_variant', 'PVT-CASCADE'),
            getattr(args, 'img_size', getattr(args, 'testsize', None)), args.seed), flush=True)
        return args
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.error(str(error))
