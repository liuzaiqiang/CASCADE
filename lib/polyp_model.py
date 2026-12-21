"""Construct the original CASCADE variants for binary Polyp segmentation."""

from lib.project_paths import PVT_WEIGHT

PVT_VARIANT = 'PVT-CASCADE'
TRANS_VARIANT = 'TransCASCADE'
POLYP_VARIANTS = (PVT_VARIANT, TRANS_VARIANT)
TRANS_ENCODER = 'R50-ViT-B_16'


def add_polyp_model_args(parser):
    parser.add_argument('--model_variant', choices=POLYP_VARIANTS, default=PVT_VARIANT)
    parser.add_argument('--vit_name', default=TRANS_ENCODER)
    parser.add_argument('--n_skip', type=int, default=3)
    parser.add_argument('--vit_patches_size', type=int, default=16)


def validate_polyp_model_args(args, img_size):
    if args.model_variant == TRANS_VARIANT:
        if (args.vit_name, args.n_skip, args.vit_patches_size) != (TRANS_ENCODER, 3, 16):
            raise ValueError('Polyp TransCASCADE requires R50-ViT-B_16, n_skip=3 and vit_patches_size=16')
        if img_size < 32 or img_size % 16:
            raise ValueError('TransCASCADE image size must be a multiple of 16 and at least 32')
    elif img_size <= 0 or img_size % 32:
        raise ValueError('PVT-CASCADE image size must be a positive multiple of 32')


def polyp_training_scales(variant):
    # The hybrid encoder uses a fixed positional grid for the whole run.
    return (1.0,) if variant == TRANS_VARIANT else (0.75, 1.0, 1.25)


def polyp_pretrained_path(args):
    if args.pretrained_weight:
        return args.pretrained_weight
    if args.model_variant == PVT_VARIANT:
        return PVT_WEIGHT
    from lib.vit_seg_configs import get_r50_b16_config

    return get_r50_b16_config().pretrained_path


def build_polyp_model(args, img_size, pretrained_path=None):
    from lib.networks import PVT_CASCADE, TransCASCADE

    if args.model_variant == PVT_VARIANT:
        return PVT_CASCADE(n_class=1, pretrained=pretrained_path is not None,
                           pretrained_path=pretrained_path)

    from lib.vit_seg_configs import get_r50_b16_config

    config = get_r50_b16_config()
    config.n_classes = 1
    config.n_skip = args.n_skip
    grid = img_size // args.vit_patches_size
    config.patches.grid = (grid, grid)
    model = TransCASCADE(config, img_size=img_size, num_classes=1)
    if pretrained_path is not None:
        import numpy as np
        from lib.file_load_audit import audit_load

        with audit_load('encoder_pretrained', pretrained_path, encoder=args.vit_name, loader='ViT load_from'):
            with np.load(pretrained_path, allow_pickle=False) as weights:
                model.load_from(weights)
    return model
