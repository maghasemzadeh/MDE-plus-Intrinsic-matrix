import argparse
import logging
import math
import os
import sys
import pprint
import random
from datetime import datetime

import warnings
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.optim import AdamW
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

# Add metric_depth directory to path for imports
_metric_depth_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                   'models', 'raw_models', 'DepthAnythingV2-revised', 'metric_depth')
if _metric_depth_path not in sys.path:
    sys.path.insert(0, _metric_depth_path)

# Import training datasets from datasets folder
from datasets.training_datasets import (
    VKITTI2TrainingDataset,
    KITTITrainingDataset,
    NYUTrainingDataset,
    DIODETrainingDataset,
    MiddleburyTrainingDataset,
    CityscapesTrainingDataset,
    RobustDataset,
)

# Import other datasets from metric_depth (for hypersim, etc.)
from dataset.hypersim import Hypersim
GenericDatasetWithIntrinsics = None

# Import metric model from metric_depth path
from depth_anything_v2.dpt import DepthAnythingV2 as DepthAnythingV2Metric
from util.dist_helper import setup_distributed
from util.loss import SiLogLoss, ScaleShiftInvariantLoss
from util.lora import inject_lora, is_lora_param, merged_state_dict, parse_targets
from util.metric import eval_depth, eval_depth_scale_aligned, compute_scale_and_shift
from util.utils import init_log

# Path to basic (relative depth) model in the revised DepthAnythingV2
_basic_model_parent_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         'models', 'raw_models', 'DepthAnythingV2-revised')


def get_basic_depth_anything_v2():
    """Import and return the basic DepthAnythingV2 model class (relative depth, with intrinsics support)."""
    # Add the parent path to sys.path so we can import depth_anything_v2 as a package
    if _basic_model_parent_path not in sys.path:
        sys.path.insert(0, _basic_model_parent_path)

    # Import the module as a proper package to support relative imports
    from depth_anything_v2.dpt import DepthAnythingV2 as DepthAnythingV2Basic
    return DepthAnythingV2Basic


parser = argparse.ArgumentParser(description='Depth Anything V2 for Metric/Basic Depth Estimation')

parser.add_argument('--encoder', default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
parser.add_argument('--datasets', default='hypersim',
                    help='Comma-separated list of datasets to train on (e.g., "vkitti,diode"). '
                         'Supported: hypersim, vkitti, vkitti_exp, nyu, diode, middlebury, kitti, kitti_exp, cityscapes')
parser.add_argument('--model-type', default='basic', choices=['metric', 'basic'],
                    help='Model type: metric (absolute depth in meters) or basic (relative depth with scale ambiguity)')
parser.add_argument('--img-size', default=518, type=int)
parser.add_argument('--min-depth', default=0.001, type=float)
parser.add_argument('--max-depth', default=20, type=float)
parser.add_argument('--epochs', default=40, type=int)
parser.add_argument('--bs', default=2, type=int)
parser.add_argument('--lr', default=0.000005, type=float)
parser.add_argument('--pretrained-from', type=str, help='Path to pretrained checkpoint (full model or just pretrained weights). Can be relative to project root or metric_depth/checkpoints')
parser.add_argument('--save-path', type=str, required=True, help='Path to save checkpoints. Can be relative to project root')
parser.add_argument('--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)
parser.add_argument('--model-variant', default='revised', choices=['base', 'revised'],
                    help='Model variant: base (original DA2, no intrinsics support) or revised (DA2 with camera intrinsics support). '
                         'Use base for a fair baseline comparison without intrinsics.')
parser.add_argument('--use-camera-intrinsics', action='store_true', help='Enable camera intrinsics support (only valid with --model-variant revised)')
parser.add_argument('--cam-token-inject-layer', type=int, default=None, help='Layer index to inject camera token (None = first layer)')
parser.add_argument('--freeze-dinov2', action='store_true', help='Freeze DINOv2 backbone (default: True, recommended)')
parser.add_argument('--unfreeze-dinov2', action='store_true', help='Unfreeze DINOv2 backbone (not recommended for initial training)')
parser.add_argument('--teacher-checkpoint', type=str, help='Path to teacher model checkpoint for knowledge distillation')
parser.add_argument('--use-distillation', action='store_true', help='Enable teacher-student knowledge distillation')
parser.add_argument('--head-lr-multiplier', type=float, default=10.0, help='Learning rate multiplier for depth_head and cam_encoder (default: 10.0, try 1.0-5.0 for stability)')
parser.add_argument('--grad-clip', type=float, default=None, help='Gradient clipping max norm (e.g., 1.0 for stability)')
parser.add_argument('--accumulate-grad', type=int, default=1, help='Number of gradient accumulation steps (default: 1, no accumulation)')
parser.add_argument('--warmup-epochs', type=int, default=0, help='Number of warmup epochs with linear learning rate ramp-up (default: 0, no warmup)')
parser.add_argument('--test', action='store_true',
                    help='Test mode: save best.pth and latest.pth every N iterations (see --test-save-every) '
                         'so you can sanity-check training early without waiting for a full epoch.')
parser.add_argument('--test-save-every', type=int, default=1000,
                    help='When --test: save checkpoints every N training iterations (default: 10)')
parser.add_argument('--focal-jitter', type=float, default=0.0,
                    help='Focal-depth rescale augmentation (NYU): per sample draw alpha log-uniform '
                         'in [1/m, m], scale fx, fy and GT depth by alpha, pixels untouched. '
                         '0 or 1 disables. Makes scale unresolvable without intrinsics.')
parser.add_argument('--silog-lambda', type=float, default=0.5,
                    help='SiLog loss lambda (default 0.5). Lower values forgive less of the '
                         'global-scale error component, which is what intrinsics inform.')
parser.add_argument('--seed', type=int, default=None,
                    help='Seed torch/numpy/random and the train DataLoader so paired runs see '
                         'identical data order, flips, zoom-crops and focal-jitter draws.')
parser.add_argument('--multidomain', type=str, default=None,
                    help='Mixed-domain training through datasets/multidomain.py (shared exact-K '
                         'augmentation, true per-dataset intrinsics, domain-balanced sampling): '
                         'comma-separated domain:samples_per_epoch, e.g. '
                         '"nyu:2000,kitti:2000,vkitti:2000,cityscapes:2000". Replaces --datasets.')
parser.add_argument('--zoom-max', type=float, default=1.0,
                    help='(--multidomain) max zoom-crop factor of the K-exact FoV augmentation; 1 disables')
parser.add_argument('--val-per-domain', type=int, default=50,
                    help='(--multidomain) held-out validation images per domain')
parser.add_argument('--aspect-max', type=float, default=0.0,
                    help='(--multidomain) random window aspect in [1, aspect-max] so the camera '
                         "encoder's aspect feature stops identifying the dataset; 0 disables")
parser.add_argument('--res-jitter', type=float, default=0.0,
                    help='(--multidomain) virtual-resolution jitter: K and image size scaled by '
                         'r in [1/m, m] (pixels untouched), so the image-area feature is '
                         'uninformative; 0 disables')
parser.add_argument('--jpeg-aug', action='store_true',
                    help='(--multidomain) re-compress half of all training images as JPEG '
                         '(quality 70-95) so compression cannot identify the dataset')
parser.add_argument('--photo-aug', action='store_true',
                    help='(--multidomain) appearance randomisation against dataset shortcuts: JPEG 40-95, '
                         'gamma, white balance, grayscale, blur, noise; own random stream, so the '
                         'geometric augmentation draws equal those of a run without it')
parser.add_argument('--kitti-rgb', choices=['jpg', 'png'], default='jpg',
                    help='(--multidomain) KITTI training RGB: JPEG-95 copies (jpg) or the '
                         'original lossless PNGs (png), which match the PNG test images')
parser.add_argument('--cam-features', type=str, default=None,
                    help='comma-separated camera-descriptor features (see cam_enc.py); default = the 9-D descriptor')
parser.add_argument('--cam-encoder', choices=['transformer', 'mlp'], default='transformer',
                    help='camera encoder body: transformer (2-layer MLP + 4 transformer blocks, every '
                         'reported model) or mlp (plain 3-layer MLP, zero-initialised output)')
parser.add_argument('--canonical-focal', type=float, default=0.0,
                    help='(camera-aware models) predict depth in a canonical camera: the output '
                         'is multiplied by f_net / F, f_net = fy * (network-input short side) / '
                         '(image short side), so focal jitter leaves targets unchanged and zoom '
                         'matches appearance (Metric3D-style). 0 disables')
parser.add_argument('--lora-rank', type=int, default=0,
                    help='LoRA rank for the frozen DINOv2 backbone (0 = no LoRA). The backbone weights '
                         'stay frozen and only low-rank updates are trained; checkpoints are saved with '
                         'the updates merged, so they load like any other checkpoint. Typical: 4-16')
parser.add_argument('--lora-alpha', type=float, default=None,
                    help='LoRA scaling numerator; the update is scaled by alpha / rank (default: alpha = rank)')
parser.add_argument('--lora-targets', type=str, default='q,v',
                    help='comma-separated backbone layers that get LoRA: q, k, v (attention), '
                         'proj (attention output), fc1, fc2 (block MLP). Default: q,v')
parser.add_argument('--lora-lr-multiplier', type=float, default=None,
                    help='learning-rate multiplier for the LoRA weights, relative to --lr '
                         '(default: same as --head-lr-multiplier)')
parser.add_argument('--num-workers', type=int, default=4)
parser.add_argument('--amp', action='store_true',
                    help='bf16 autocast for model forward passes (loss stays fp32)')


def canonical_scale(intrinsics, size_hw, net_short, canonical_focal):
    """(B, 1, 1) factor f_net / F mapping canonical-camera depth to metric depth."""
    fy = intrinsics[:, 1, 1]
    short = torch.minimum(size_hw[:, 0], size_hw[:, 1]).to(fy.dtype)
    return (fy * net_short / short / canonical_focal)[:, None, None]


def get_device():
    """Get the best available device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def generate_run_name(args) -> str:
    """
    Generate a unique, descriptive run name for TensorBoard based on training parameters.
    This name will appear in TensorBoard as the run identifier.
    
    Args:
        args: Parsed command-line arguments
    
    Returns:
        A string with format: modeltype_encoder_dataset[_intrinsics][_distill]_lr{lr}_bs{bs}_timestamp
    """
    components = []

    # Model variant (base vs revised)
    components.append(args.model_variant)

    # Model type
    components.append(args.model_type)
    
    # Encoder
    components.append(args.encoder)
    
    # Dataset(s) - join with '+' if multiple
    dataset_names = [d.strip().lower() for d in args.datasets.split(',')]
    components.append('+'.join(dataset_names))
    
    # Camera intrinsics flag
    if args.use_camera_intrinsics:
        components.append('intrinsics')
        if args.cam_token_inject_layer is not None:
            components.append(f'layer{args.cam_token_inject_layer}')
    
    # Knowledge distillation flag
    if args.use_distillation:
        components.append('distill')
    
    # Learning rate (important hyperparameter)
    lr_str = f"{args.lr:.0e}".replace('e-0', 'e-').replace('e+0', 'e').replace('.0', '')
    components.append(f'lr{lr_str}')
    
    # Batch size (important hyperparameter)
    components.append(f'bs{args.bs}')
    
    # Head LR multiplier if different from default
    if args.head_lr_multiplier != 10.0:
        components.append(f'headlr{args.head_lr_multiplier}')
    
    # Add timestamp for uniqueness and to know when run was executed
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    components.append(timestamp)
    
    return '_'.join(components)


def detect_encoder_from_checkpoint(checkpoint_path: str) -> str:
    """
    Detect encoder type from checkpoint by examining tensor shapes.
    
    Args:
        checkpoint_path: Path to checkpoint file
    
    Returns:
        Encoder type: 'vits', 'vitb', 'vitl', or 'vitg'
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
    elif isinstance(checkpoint, dict) and checkpoint:
        # Check if any key contains 'pretrained' (indicating it's a state dict)
        # This handles both 'pretrained.*' keys and direct state dicts
        has_pretrained_key = any('pretrained' in str(k) for k in checkpoint.keys())
        if has_pretrained_key:
            state_dict = checkpoint
        else:
            # Assume it's a state dict if it's a dict but doesn't have 'model' key
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # Check patch_embed.proj.weight shape to determine encoder
    if 'pretrained.patch_embed.proj.weight' in state_dict:
        weight_shape = state_dict['pretrained.patch_embed.proj.weight'].shape
        embed_dim = weight_shape[0]
    elif 'patch_embed.proj.weight' in state_dict:
        weight_shape = state_dict['patch_embed.proj.weight'].shape
        embed_dim = weight_shape[0]
    else:
        # Try cls_token as fallback
        if 'pretrained.cls_token' in state_dict:
            embed_dim = state_dict['pretrained.cls_token'].shape[-1]
        elif 'cls_token' in state_dict:
            embed_dim = state_dict['cls_token'].shape[-1]
        else:
            # Default to vitl if cannot detect
            return 'vitl'
    
    # Map embed_dim to encoder type
    if embed_dim == 384:
        return 'vits'
    elif embed_dim == 768:
        return 'vitb'
    elif embed_dim == 1024:
        return 'vitl'
    elif embed_dim == 1536:
        return 'vitg'
    else:
        # Default to vitl if unknown
        return 'vitl'


def main():
    args = parser.parse_args()

    # Validate model-variant / intrinsics combination
    if args.model_variant == 'base' and args.use_camera_intrinsics:
        raise ValueError(
            "--use-camera-intrinsics is not compatible with --model-variant base. "
            "The base model does not have a camera encoder. "
            "Use --model-variant revised to enable camera intrinsics support."
        )
    if args.canonical_focal and not args.use_camera_intrinsics:
        raise ValueError("--canonical-focal rescales by the focal length and needs --use-camera-intrinsics")
    # Ensure base variant never receives intrinsics (safety guard)
    if args.model_variant == 'base':
        args.use_camera_intrinsics = False
        args.cam_token_inject_layer = None

    # Ignore numpy warnings (RankWarning was removed in newer numpy versions)
    try:
        warnings.simplefilter('ignore', np.RankWarning)
    except AttributeError:
        # RankWarning doesn't exist in newer numpy versions, ignore it
        pass

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    
    logger = init_log('global', logging.INFO)
    logger.propagate = 0
    
    # Print initial message immediately
    print("Starting training script...")
    sys.stdout.flush()
    
    # Get project root directory first (needed for path resolution)
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # Determine device
    device = get_device()
    print(f"Detected device: {device}")
    sys.stdout.flush()
    logger.info(f'Detected device: {device}')
    
    # Only use distributed training if CUDA is available and RANK/WORLD_SIZE are set
    if device.type == 'cuda':
        # Check if distributed training environment variables are set
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            print("Initializing distributed training...")
            sys.stdout.flush()
            logger.info('Initializing distributed training...')
            rank, world_size = setup_distributed(port=args.port)
        else:
            # Not in distributed mode, use single GPU
            rank, world_size = 0, 1
            print(f"Using single GPU: {device}")
            sys.stdout.flush()
            logger.info(f'Using device: {device} (single GPU, distributed training not initialized)')
    else:
        rank, world_size = 0, 1
        print(f"Using device: {device} (CPU/MPS mode)")
        sys.stdout.flush()
        logger.info(f'Using device: {device} (distributed training disabled for non-CUDA devices)')
    
    # Resolve base save path (run name will be generated after encoder detection)
    if not os.path.isabs(args.save_path):
        base_save_path = os.path.join(project_root, args.save_path)
    else:
        base_save_path = args.save_path
    os.makedirs(base_save_path, exist_ok=True)
    
    # TensorBoard writer will be created after encoder detection and run name generation
    writer = None
    
    cudnn.enabled = True
    cudnn.benchmark = True
    
    size = (args.img_size, args.img_size)
    
    md_trainset = md_sampler = md_valset = None
    if args.multidomain:
        from datasets.multidomain import build_multidomain
        md_trainset, md_sampler, md_valset, md_names = build_multidomain(
            args.multidomain, net=args.img_size, zoom_max=args.zoom_max,
            focal_jitter=args.focal_jitter, seed=args.seed or 0,
            val_per_domain=args.val_per_domain, aspect_max=args.aspect_max,
            res_jitter=args.res_jitter, jpeg_aug=args.jpeg_aug, kitti_rgb=args.kitti_rgb,
            photo_aug=args.photo_aug)
        args.datasets = ','.join(md_names)
        if rank == 0:
            for r, n in zip(md_trainset.readers, md_sampler.per_domain):
                print(f"  multidomain train: {r.name}: {len(r)} records, {n} samples/epoch")
            print(f"  multidomain val: {len(md_valset)} images; zoom_max={args.zoom_max}, "
                  f"focal_jitter={args.focal_jitter}")
            sys.stdout.flush()

    # Parse datasets (comma-separated list)
    dataset_names = [d.strip().lower() for d in args.datasets.split(',')]

    if rank == 0:
        print(f"Loading training datasets: {dataset_names}...")
        sys.stdout.flush()
        logger.info(f'Loading training datasets: {dataset_names}')
    
    def create_train_dataset(dataset_name):
        """Create a training dataset by name."""
        if dataset_name == 'hypersim':
            train_file = os.path.join(_metric_depth_path, 'dataset', 'splits', 'hypersim', 'train.txt')
            return Hypersim(train_file, 'train', size=size)
        elif dataset_name in ('vkitti', 'vkitti_exp'):
            if dataset_name == 'vkitti_exp':
                exp_root = os.environ.get(
                    'VKITTI_EXP_ROOT',
                    os.path.join(project_root, 'datasets', 'raw_data', 'vkitti_experiment')
                )
                train_file = os.path.join(exp_root, 'splits', 'train.txt')
            else:
                train_file = os.path.join(project_root, 'datasets', 'raw_data', 'vkitti', 'splits', 'train.txt')
            if not os.path.exists(train_file):
                raise FileNotFoundError(
                    f"VKITTI training file not found: {train_file}\n"
                    f"Please ensure the train.txt file exists in datasets/raw_data/vkitti/splits/"
                )
            if rank == 0:
                print(f"Initializing VKITTI training dataset...")
                sys.stdout.flush()
            dataset = VKITTI2TrainingDataset(train_file, 'train', size=size)
            if rank == 0:
                print(f"VKITTI training dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name == 'nyu':
            nyu_mat_file = os.path.join(project_root, 'datasets', 'raw_data', 'nyu', 'nyu_depth_v2_labeled.mat')
            if not os.path.exists(nyu_mat_file):
                raise FileNotFoundError(
                    f"NYU Depth V2 .mat file not found: {nyu_mat_file}\n"
                    f"Please download the labeled subset from:\n"
                    f"https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html\n"
                    f"and place nyu_depth_v2_labeled.mat in: {os.path.dirname(nyu_mat_file)}"
                )
            if rank == 0:
                print(f"Initializing NYU Depth V2 training dataset...")
                sys.stdout.flush()
            # The zoom-crop frame (518x686) cannot be batched with the square
            # crops of the other legacy datasets, so mixed runs use NYU's square crop.
            dataset = NYUTrainingDataset(nyu_mat_file, 'train', size=size,
                                         intrinsics_aug=len(dataset_names) == 1,
                                         focal_jitter=args.focal_jitter)
            if rank == 0:
                print(f"NYU training dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name == 'diode':
            diode_path = os.path.join(project_root, 'datasets', 'raw_data', 'diode')
            if not os.path.exists(diode_path):
                raise FileNotFoundError(
                    f"DIODE dataset not found: {diode_path}\n"
                    f"Please ensure the DIODE dataset is placed in: {diode_path}"
                )
            if rank == 0:
                print(f"Initializing DIODE training dataset...")
                sys.stdout.flush()
            dataset = DIODETrainingDataset(diode_path, 'train', size=size)
            if rank == 0:
                print(f"DIODE training dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name == 'middlebury':
            middlebury_path = os.path.join(project_root, 'datasets', 'raw_data', 'middlebury')
            if not os.path.exists(middlebury_path):
                raise FileNotFoundError(
                    f"Middlebury dataset not found: {middlebury_path}\n"
                    f"Please download Middlebury Stereo Evaluation data and place scenes in:\n"
                    f"  {middlebury_path}/{{scene_name}}/\n"
                    f"Each scene needs: calib.txt, im0.png, im1.png, disp0.pfm, disp1.pfm"
                )
            if rank == 0:
                print(f"Initializing Middlebury training dataset...")
                sys.stdout.flush()
            dataset = MiddleburyTrainingDataset(middlebury_path, 'train', size=size)
            if rank == 0:
                print(f"Middlebury training dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name in ('kitti', 'kitti_exp'):
            # kitti_exp is an isolated file-list dataset used for controlled
            # experiments.  Its root is supplied through KITTI_EXP_ROOT so
            # the canonical KITTI tree and prior runs are never modified.
            if dataset_name == 'kitti_exp':
                kitti_path = os.environ.get(
                    'KITTI_EXP_ROOT',
                    os.path.join(project_root, 'datasets', 'raw_data', 'kitti_experiment')
                )
            else:
                kitti_path = os.path.join(project_root, 'datasets', 'raw_data', 'kitti')
            if not os.path.exists(kitti_path):
                raise FileNotFoundError(
                    f"KITTI dataset not found: {kitti_path}\n"
                    f"Please ensure the KITTI dataset is placed in: {kitti_path}"
                )
            if rank == 0:
                print(f"Initializing KITTI training dataset...")
                sys.stdout.flush()
            dataset = KITTITrainingDataset(kitti_path, 'train', size=size)
            if rank == 0:
                print(f"KITTI training dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name == 'cityscapes':
            cityscapes_path = os.path.join(project_root, 'datasets', 'raw_data', 'cityscapes')
            if not os.path.isdir(cityscapes_path):
                cityscapes_path = os.path.join(project_root, 'datasets', 'raw_data', 'CityScapes')
            if not os.path.isdir(cityscapes_path):
                raise FileNotFoundError(
                    f"Cityscapes dataset not found. Tried:\n"
                    f"  - {os.path.join(project_root, 'datasets', 'raw_data', 'cityscapes')}\n"
                    f"  - {os.path.join(project_root, 'datasets', 'raw_data', 'CityScapes')}\n"
                    f"Please ensure Cityscapes (leftImg8bit/ and disparity/ for train/val) is placed in one of these paths."
                )
            if rank == 0:
                print(f"Initializing Cityscapes training dataset...")
                sys.stdout.flush()
            dataset = CityscapesTrainingDataset(cityscapes_path, 'train', size=size)
            if rank == 0:
                print(f"Cityscapes training dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        else:
            # Try generic dataset with intrinsics support
            if GenericDatasetWithIntrinsics is None:
                raise NotImplementedError(
                    f"Unknown dataset: '{dataset_name}'. "
                    f"Supported datasets: hypersim, vkitti, vkitti_exp, nyu, diode, middlebury, kitti, kitti_exp, cityscapes"
                )
            train_filelist = os.path.join(_metric_depth_path, 'dataset', 'splits', dataset_name, 'train.txt')
            if os.path.exists(train_filelist):
                return GenericDatasetWithIntrinsics(train_filelist, 'train', size=size)
            else:
                raise NotImplementedError(
                    f"Dataset '{dataset_name}' not found. "
                    f"Supported datasets: hypersim, vkitti, vkitti_exp, nyu, diode, middlebury, kitti, kitti_exp, cityscapes"
                )
    
    # Create training datasets
    train_datasets = []
    for dataset_name in ([] if args.multidomain else dataset_names):
        train_datasets.append(create_train_dataset(dataset_name))

    # Combine datasets if multiple
    if args.multidomain:
        trainset = md_trainset
    elif len(train_datasets) == 1:
        trainset = train_datasets[0]
    else:
        from torch.utils.data import ConcatDataset
        trainset = ConcatDataset(train_datasets)
        if rank == 0:
            print(f"Combined training dataset: {len(trainset)} samples from {len(train_datasets)} datasets")
            sys.stdout.flush()
            logger.info(f'Combined training dataset: {len(trainset)} samples from {len(train_datasets)} datasets')
    
    # Wrap with RobustDataset to skip corrupted samples (e.g., libpng CRC errors)
    trainset = RobustDataset(trainset)

    # Use distributed sampler only if world_size > 1
    # pin_memory only works with CUDA
    # On macOS, use num_workers=0 to avoid multiprocessing issues (spawn vs fork)
    pin_memory = (device.type == 'cuda')
    num_workers = 0 if sys.platform == 'darwin' else args.num_workers

    if rank == 0:
        print(f"Creating training DataLoader (num_workers={num_workers})...")
        sys.stdout.flush()
        logger.info(f'Creating training DataLoader with num_workers={num_workers}')
    
    # With --seed, pin the shuffle order and worker RNG streams to the seed so
    # paired runs (revised vs base) iterate identical samples with identical
    # augmentation draws, regardless of how much RNG model construction used.
    train_generator = None
    worker_init = None
    if args.seed is not None:
        train_generator = torch.Generator()
        train_generator.manual_seed(args.seed)

        def worker_init(worker_id):
            worker_seed = torch.initial_seed() % 2**32
            np.random.seed(worker_seed)
            random.seed(worker_seed)

    if md_sampler is not None:
        # (index, aug_seed) pairs: augmentation is a function of the sampled
        # seed only, so paired runs match regardless of worker scheduling
        trainloader = DataLoader(trainset, batch_size=args.bs, pin_memory=pin_memory, num_workers=num_workers,
                                 drop_last=True, sampler=md_sampler, worker_init_fn=worker_init,
                                 persistent_workers=num_workers > 0)
    elif world_size > 1:
        trainsampler = torch.utils.data.distributed.DistributedSampler(trainset)
        trainloader = DataLoader(trainset, batch_size=args.bs, pin_memory=pin_memory, num_workers=num_workers, drop_last=True, sampler=trainsampler, worker_init_fn=worker_init)
    else:
        trainloader = DataLoader(trainset, batch_size=args.bs, pin_memory=pin_memory, num_workers=num_workers, drop_last=True, shuffle=True, generator=train_generator, worker_init_fn=worker_init)
    
    if rank == 0:
        print(f"Loading validation datasets: {dataset_names}...")
        sys.stdout.flush()
        logger.info(f'Loading validation datasets: {dataset_names}')
    
    def create_val_dataset(dataset_name):
        """Create a validation dataset by name."""
        if dataset_name == 'hypersim':
            val_file = os.path.join(_metric_depth_path, 'dataset', 'splits', 'hypersim', 'val.txt')
            return Hypersim(val_file, 'val', size=size)
        elif dataset_name in ('vkitti', 'vkitti_exp'):
            if dataset_name == 'vkitti_exp':
                exp_root = os.environ.get(
                    'VKITTI_EXP_ROOT',
                    os.path.join(project_root, 'datasets', 'raw_data', 'vkitti_experiment')
                )
                vkitti_val_file = os.path.join(exp_root, 'splits', 'val.txt')
                vkitti_train_file = os.path.join(exp_root, 'splits', 'train.txt')
            else:
                vkitti_val_file = os.path.join(project_root, 'datasets', 'raw_data', 'vkitti', 'splits', 'val.txt')
                vkitti_train_file = os.path.join(project_root, 'datasets', 'raw_data', 'vkitti', 'splits', 'train.txt')
            
            if os.path.exists(vkitti_val_file):
                if rank == 0:
                    print(f"Initializing VKITTI validation dataset...")
                    sys.stdout.flush()
                dataset = VKITTI2TrainingDataset(vkitti_val_file, 'val', size=size)
                if rank == 0:
                    print(f"VKITTI validation dataset loaded: {len(dataset)} samples")
                    sys.stdout.flush()
                return dataset
            elif os.path.exists(vkitti_train_file):
                if rank == 0:
                    print(f"Initializing VKITTI validation dataset from train.txt...")
                    sys.stdout.flush()
                    logger.warning(f'VKITTI val.txt not found, using train.txt for validation')
                dataset = VKITTI2TrainingDataset(vkitti_train_file, 'val', size=size)
                if rank == 0:
                    print(f"VKITTI validation dataset loaded: {len(dataset)} samples")
                    sys.stdout.flush()
                return dataset
            else:
                raise FileNotFoundError(
                    f"VKITTI validation file not found. Tried:\n"
                    f"  - {vkitti_val_file}\n"
                    f"  - {vkitti_train_file}"
                )
        elif dataset_name == 'nyu':
            nyu_mat_file = os.path.join(project_root, 'datasets', 'raw_data', 'nyu', 'nyu_depth_v2_labeled.mat')
            if rank == 0:
                print(f"Initializing NYU Depth V2 validation dataset...")
                sys.stdout.flush()
            dataset = NYUTrainingDataset(nyu_mat_file, 'val', size=size)
            if rank == 0:
                print(f"NYU validation dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name == 'diode':
            diode_path = os.path.join(project_root, 'datasets', 'raw_data', 'diode')
            if rank == 0:
                print(f"Initializing DIODE validation dataset...")
                sys.stdout.flush()
            dataset = DIODETrainingDataset(diode_path, 'val', size=size)
            if rank == 0:
                print(f"DIODE validation dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name == 'middlebury':
            middlebury_path = os.path.join(project_root, 'datasets', 'raw_data', 'middlebury')
            if rank == 0:
                print(f"Initializing Middlebury validation dataset...")
                sys.stdout.flush()
            dataset = MiddleburyTrainingDataset(middlebury_path, 'val', size=size)
            if rank == 0:
                print(f"Middlebury validation dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name in ('kitti', 'kitti_exp'):
            if dataset_name == 'kitti_exp':
                kitti_path = os.environ.get(
                    'KITTI_EXP_ROOT',
                    os.path.join(project_root, 'datasets', 'raw_data', 'kitti_experiment')
                )
            else:
                kitti_path = os.path.join(project_root, 'datasets', 'raw_data', 'kitti')
            if rank == 0:
                print(f"Initializing KITTI validation dataset...")
                sys.stdout.flush()
            dataset = KITTITrainingDataset(kitti_path, 'val', size=size)
            if rank == 0:
                print(f"KITTI validation dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        elif dataset_name == 'cityscapes':
            cityscapes_path = os.path.join(project_root, 'datasets', 'raw_data', 'cityscapes')
            if not os.path.isdir(cityscapes_path):
                cityscapes_path = os.path.join(project_root, 'datasets', 'raw_data', 'CityScapes')
            if not os.path.isdir(cityscapes_path):
                raise FileNotFoundError(
                    f"Cityscapes dataset not found. Tried:\n"
                    f"  - {os.path.join(project_root, 'datasets', 'raw_data', 'cityscapes')}\n"
                    f"  - {os.path.join(project_root, 'datasets', 'raw_data', 'CityScapes')}"
                )
            if rank == 0:
                print(f"Initializing Cityscapes validation dataset...")
                sys.stdout.flush()
            dataset = CityscapesTrainingDataset(cityscapes_path, 'val', size=size)
            if rank == 0:
                print(f"Cityscapes validation dataset loaded: {len(dataset)} samples")
                sys.stdout.flush()
            return dataset
        else:
            # Try generic dataset with intrinsics support
            if GenericDatasetWithIntrinsics is None:
                raise NotImplementedError(
                    f"Unknown dataset: '{dataset_name}'. "
                    f"Supported datasets: hypersim, vkitti, vkitti_exp, nyu, diode, middlebury, kitti, kitti_exp, cityscapes"
                )
            val_filelist = os.path.join(_metric_depth_path, 'dataset', 'splits', dataset_name, 'val.txt')
            if os.path.exists(val_filelist):
                return GenericDatasetWithIntrinsics(val_filelist, 'val', size=size)
            else:
                raise NotImplementedError(
                    f"Dataset '{dataset_name}' not found. "
                    f"Supported datasets: hypersim, vkitti, vkitti_exp, nyu, diode, middlebury, kitti, kitti_exp, cityscapes"
                )
    
    # Create validation datasets
    val_datasets = []
    for dataset_name in ([] if args.multidomain else dataset_names):
        val_datasets.append(create_val_dataset(dataset_name))

    # Combine datasets if multiple
    if args.multidomain:
        valset = md_valset
    elif len(val_datasets) == 1:
        valset = val_datasets[0]
    else:
        from torch.utils.data import ConcatDataset
        valset = ConcatDataset(val_datasets)
        if rank == 0:
            print(f"Combined validation dataset: {len(valset)} samples from {len(val_datasets)} datasets")
            sys.stdout.flush()
            logger.info(f'Combined validation dataset: {len(valset)} samples from {len(val_datasets)} datasets')
    # Wrap with RobustDataset to skip corrupted samples
    valset = RobustDataset(valset)
    # Use distributed sampler only if world_size > 1
    # pin_memory only works with CUDA
    # On macOS, use num_workers=0 to avoid multiprocessing issues (spawn vs fork)
    pin_memory = (device.type == 'cuda')
    num_workers = 0 if sys.platform == 'darwin' else args.num_workers

    if rank == 0:
        print(f"Creating validation DataLoader (num_workers={num_workers})...")
        sys.stdout.flush()
        logger.info(f'Creating validation DataLoader with num_workers={num_workers}')
    
    if world_size > 1:
        valsampler = torch.utils.data.distributed.DistributedSampler(valset)
        valloader = DataLoader(valset, batch_size=1, pin_memory=pin_memory, num_workers=num_workers, drop_last=True, sampler=valsampler)
    else:
        valloader = DataLoader(valset, batch_size=1, pin_memory=pin_memory, num_workers=num_workers, drop_last=True)
    
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if device.type == 'cuda' else 0
    
    if rank == 0:
        logger.info(f'Using device: {device}')
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    
    # Detect encoder from checkpoint if pretrained_from is provided
    encoder_to_use = args.encoder
    if args.pretrained_from:
        # Resolve checkpoint path first
        if not os.path.isabs(args.pretrained_from):
            checkpoint_path_temp = os.path.join(project_root, args.pretrained_from)
            if not os.path.exists(checkpoint_path_temp):
                model_root = os.path.join(project_root, 'models', 'raw_models', 'DepthAnythingV2-revised')
                checkpoint_path_temp = os.path.join(model_root, 'checkpoints', os.path.basename(args.pretrained_from))
            if not os.path.exists(checkpoint_path_temp):
                checkpoint_path_temp = os.path.join(_metric_depth_path, 'checkpoints', os.path.basename(args.pretrained_from))
            if not os.path.exists(checkpoint_path_temp):
                checkpoint_path_temp = args.pretrained_from
        else:
            checkpoint_path_temp = args.pretrained_from
        
        if os.path.exists(checkpoint_path_temp):
            detected_encoder = detect_encoder_from_checkpoint(checkpoint_path_temp)
            if detected_encoder != args.encoder:
                if rank == 0:
                    logger.warning(
                        f"Encoder mismatch detected! "
                        f"Checkpoint uses '{detected_encoder}' but --encoder={args.encoder} was specified. "
                        f"Using '{detected_encoder}' from checkpoint to avoid shape mismatches."
                    )
                    print(f"⚠️  Warning: Auto-correcting encoder from '{args.encoder}' to '{detected_encoder}' based on checkpoint")
                    sys.stdout.flush()
                encoder_to_use = detected_encoder
            else:
                if rank == 0:
                    logger.info(f"Checkpoint encoder matches specified encoder: {args.encoder}")
    
    # Generate unique run name with the correct encoder (after potential auto-correction)
    # Temporarily update args.encoder for run name generation
    original_encoder = args.encoder
    args.encoder = encoder_to_use
    run_name = generate_run_name(args)
    args.encoder = original_encoder  # Restore original for consistency
    
    # Create run-specific directory
    save_path = os.path.join(base_save_path, run_name)
    os.makedirs(save_path, exist_ok=True)
    
    if rank == 0:
        print(f"Training run name: {run_name}")
        print(f"Checkpoints and logs will be saved to: {save_path}")
        print(f"To view all runs in TensorBoard, run: tensorboard --logdir {base_save_path}")
        sys.stdout.flush()
        all_args = {**vars(args), 'ngpus': world_size, 'save_path': save_path, 'run_name': run_name, 'encoder_used': encoder_to_use}
        logger.info('{}\n'.format(pprint.pformat(all_args)))
        logger.info(f'Training run name: {run_name}')
        logger.info(f'Using encoder: {encoder_to_use}')
        logger.info(f'To view all runs in TensorBoard, run: tensorboard --logdir {base_save_path}')
        
        # Initialize TensorBoard writer with run-specific directory
        # TensorBoard will use the directory name as the run name
        writer = SummaryWriter(save_path)
        
        # Add a text summary with run description for easy identification
        run_description = f"""
Training Run Summary:
- Run Name: {run_name}
- Model Variant: {args.model_variant}
- Model Type: {args.model_type}
- Encoder: {encoder_to_use}
- Datasets: {args.datasets}
- Camera Intrinsics: {args.use_camera_intrinsics}
- Learning Rate: {args.lr}
- Batch Size: {args.bs}
- Epochs: {args.epochs}
- Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        writer.add_text('run_info/description', run_description, 0)
    else:
        writer = None
    
    # Determine if we're training metric or basic model
    is_metric = args.model_type == 'metric'

    if rank == 0:
        print(f"Model type: {args.model_type} ({'absolute depth in meters' if is_metric else 'relative depth with scale ambiguity'})")
        sys.stdout.flush()
        logger.info(f'Model type: {args.model_type}')

    # Configure model kwargs based on model type
    # Both metric and basic models in the revised version support camera intrinsics
    model_kwargs = {
        **model_configs[encoder_to_use],
        'use_camera_intrinsics': args.use_camera_intrinsics,
        'cam_token_inject_layer': args.cam_token_inject_layer,
        'cam_features': args.cam_features.split(',') if args.cam_features else None,
        'cam_encoder_arch': args.cam_encoder,
    }

    if is_metric:
        # Metric model: add max_depth for scaling output to meters
        if args.max_depth != 20.0:
            model_kwargs['max_depth'] = args.max_depth

    if rank == 0:
        print(f"Initializing model (encoder: {encoder_to_use}, type: {args.model_type})...")
        sys.stdout.flush()
        logger.info(f'Initializing model with encoder: {encoder_to_use}, type: {args.model_type}')

    # Create model based on type
    if is_metric:
        model = DepthAnythingV2Metric(**model_kwargs)
    else:
        DepthAnythingV2Basic = get_basic_depth_anything_v2()
        model = DepthAnythingV2Basic(**model_kwargs)
    
    if rank == 0:
        print("Model initialized successfully")
        sys.stdout.flush()
        logger.info('Model initialized successfully')
    
    # Load checkpoint (handles both full checkpoints and pretrained-only)
    if args.pretrained_from:
        if rank == 0:
            print(f"Loading checkpoint from: {args.pretrained_from}...")
            sys.stdout.flush()
            logger.info(f'Loading checkpoint from: {args.pretrained_from}')
        
        # Resolve checkpoint path
        if not os.path.isabs(args.pretrained_from):
            # Try relative to project root first
            checkpoint_path = os.path.join(project_root, args.pretrained_from)
            if not os.path.exists(checkpoint_path):
                # Try relative to model root checkpoints (DepthAnythingV2-revised/checkpoints) - PRIMARY LOCATION
                model_root = os.path.join(project_root, 'models', 'raw_models', 'DepthAnythingV2-revised')
                checkpoint_path = os.path.join(model_root, 'checkpoints', os.path.basename(args.pretrained_from))
            if not os.path.exists(checkpoint_path):
                # Try with just the filename in model root checkpoints
                model_root = os.path.join(project_root, 'models', 'raw_models', 'DepthAnythingV2-revised')
                checkpoint_path = os.path.join(model_root, 'checkpoints', args.pretrained_from)
            if not os.path.exists(checkpoint_path):
                # Try relative to metric_depth/checkpoints (fallback)
                checkpoint_path = os.path.join(_metric_depth_path, 'checkpoints', os.path.basename(args.pretrained_from))
            if not os.path.exists(checkpoint_path):
                checkpoint_path = args.pretrained_from
        else:
            checkpoint_path = args.pretrained_from
        
        if not os.path.exists(checkpoint_path):
            if rank == 0:
                logger.warning(f"Checkpoint not found: {checkpoint_path}")
                logger.warning(f"Available checkpoints in {os.path.join(project_root, 'models', 'raw_models', 'DepthAnythingV2-revised', 'checkpoints')}:")
                checkpoints_dir = os.path.join(project_root, 'models', 'raw_models', 'DepthAnythingV2-revised', 'checkpoints')
                if os.path.exists(checkpoints_dir):
                    for f in os.listdir(checkpoints_dir):
                        if f.endswith('.pth'):
                            logger.warning(f"  - {f}")
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        if rank == 0:
            print(f"Loading checkpoint file (this may take a while for large checkpoints)...")
            sys.stdout.flush()
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if rank == 0:
            print("Checkpoint loaded, processing state dict...")
            sys.stdout.flush()
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            # Full checkpoint with 'model' key
            state_dict = checkpoint['model']
        elif isinstance(checkpoint, dict) and checkpoint:
            # Check if any key contains 'pretrained' (indicating it's a state dict)
            # This handles both 'pretrained.*' keys and direct state dicts
            has_pretrained_key = any('pretrained' in str(k) for k in checkpoint.keys())
            if has_pretrained_key:
                # Full model state dict
                state_dict = checkpoint
            else:
                # Assume it's a state dict if it's a dict but doesn't have 'model' key
                state_dict = checkpoint
        else:
            # Assume it's a state dict
            state_dict = checkpoint
        
        # Get model state dict to check shapes
        model_state_dict = model.state_dict()
        
        # Filter out cam_encoder keys and keys with size mismatches
        filtered_dict = {}
        skipped_keys = []
        for k, v in state_dict.items():
            if 'cam_encoder' in k:
                continue  # Skip cam_encoder keys
            
            # Check if key exists in model and if shapes match
            if k in model_state_dict:
                if v.shape == model_state_dict[k].shape:
                    filtered_dict[k] = v
                else:
                    skipped_keys.append(f"{k} (checkpoint: {v.shape}, model: {model_state_dict[k].shape})")
            else:
                # Key doesn't exist in model, skip it
                skipped_keys.append(f"{k} (not in model)")
        
        if rank == 0:
            print(f"Loading {len(filtered_dict)} parameters into model...")
            sys.stdout.flush()
        
        missing_keys, unexpected_keys = model.load_state_dict(filtered_dict, strict=False)
        
        if rank == 0:
            print("Checkpoint loaded successfully")
            sys.stdout.flush()
            logger.info(f'Loaded checkpoint from {checkpoint_path}')
            logger.info(f'Successfully loaded {len(filtered_dict)} parameters')
            if skipped_keys:
                logger.warning(f'Skipped {len(skipped_keys)} keys due to size mismatches or missing in model:')
                for key in skipped_keys[:10]:  # Show first 10
                    logger.warning(f'  - {key}')
                if len(skipped_keys) > 10:
                    logger.warning(f'  ... and {len(skipped_keys) - 10} more')
            if missing_keys:
                logger.info(f'Missing keys (will use random init): {len(missing_keys)} keys')
                if len(missing_keys) <= 20:
                    for key in missing_keys:
                        logger.info(f'  - {key}')
            if unexpected_keys:
                logger.warning(f'Unexpected keys: {len(unexpected_keys)} keys')

            # Detect max_depth mismatch and apply bias correction.
            # The DPT output is sigmoid(x + bias) * max_depth.  When max_depth
            # changes by a factor `ratio`, the sigmoid saturates (approaches 1.0)
            # and gradients vanish, making training impossible.
            # Fix: subtract log(ratio) from the last Conv2d bias so that
            #   sigmoid(x + bias_new) * max_depth_new ≈ sigmoid(x + bias_old) * max_depth_old
            pretrained_max_depth = None
            if isinstance(checkpoint, dict) and 'config' in checkpoint:
                pretrained_max_depth = checkpoint['config'].get('max_depth', None)
            if pretrained_max_depth is None:
                ckpt_basename = os.path.basename(checkpoint_path).lower()
                if 'hypersim' in ckpt_basename:
                    pretrained_max_depth = 20.0
                elif 'vkitti' in ckpt_basename:
                    pretrained_max_depth = 80.0
            # Only meaningful for a sigmoid * max_depth head; the unified class
            # train.py builds ends in ReLU, where subtracting log(ratio) from the
            # bias would just shift every initial prediction down.
            head_is_sigmoid = isinstance(model.depth_head.scratch.output_conv2[-1], torch.nn.Sigmoid)
            if (head_is_sigmoid and pretrained_max_depth is not None
                    and abs(pretrained_max_depth - args.max_depth) > 0.1):
                ratio = args.max_depth / pretrained_max_depth
                bias_correction = math.log(ratio)

                # The last Conv2d before Sigmoid lives at depth_head.scratch.output_conv2[2]
                bias_param_name = 'depth_head.scratch.output_conv2.2.bias'
                found_bias = False
                for name, param in model.named_parameters():
                    if name == bias_param_name:
                        old_mean = param.data.mean().item()
                        param.data -= bias_correction
                        new_mean = param.data.mean().item()
                        found_bias = True
                        logger.info(
                            f'Applied bias correction for max_depth change '
                            f'({pretrained_max_depth} → {args.max_depth}, ratio={ratio:.1f}x): '
                            f'subtracted {bias_correction:.4f} from {bias_param_name} '
                            f'(mean bias: {old_mean:.4f} → {new_mean:.4f})'
                        )
                        print(f"✅ Applied sigmoid bias correction: -{bias_correction:.4f} "
                              f"(max_depth {pretrained_max_depth} → {args.max_depth})")
                        sys.stdout.flush()
                        break

                if not found_bias:
                    logger.warning(
                        f'Could not find {bias_param_name} to apply bias correction. '
                        f'max_depth mismatch ({pretrained_max_depth} → {args.max_depth}) '
                        f'will cause sigmoid saturation and very slow convergence.'
                    )
                    print(f"⚠️  max_depth mismatch: pretrained={pretrained_max_depth}, "
                          f"training={args.max_depth} ({ratio:.1f}x) — bias correction FAILED")
                    sys.stdout.flush()

    # Freeze DINOv2 backbone (default behavior, unless explicitly unfrozen)
    freeze_dinov2 = args.freeze_dinov2 or not args.unfreeze_dinov2
    if freeze_dinov2:
        for name, param in model.named_parameters():
            if 'pretrained' in name:
                param.requires_grad = False
        if rank == 0:
            logger.info('DINOv2 backbone is FROZEN (not trainable)')
    else:
        if rank == 0:
            logger.info('DINOv2 backbone is trainable')

    # LoRA: low-rank trainable updates on the frozen backbone. Injected after the
    # pretrained weights are loaded and before the model moves to the device.
    use_lora = args.lora_rank > 0
    if use_lora:
        if not freeze_dinov2:
            raise ValueError('--lora-rank adapts a frozen backbone; do not combine it with --unfreeze-dinov2')
        lora_targets = parse_targets(args.lora_targets)
        lora_alpha = args.lora_alpha if args.lora_alpha is not None else float(args.lora_rank)
        n_wrapped = inject_lora(model.pretrained, args.lora_rank, lora_alpha, lora_targets)
        if rank == 0:
            n_lora = sum(p.numel() for n, p in model.named_parameters() if is_lora_param(n))
            msg = (f'LoRA enabled: rank={args.lora_rank}, alpha={lora_alpha:g}, targets={lora_targets}, '
                   f'{n_wrapped} layers wrapped, {n_lora:,} trainable LoRA parameters')
            print(msg)
            sys.stdout.flush()
            logger.info(msg)
    lora_config = None if not use_lora else {
        'rank': args.lora_rank, 'alpha': lora_alpha, 'targets': lora_targets, 'merged': True}
    
    # Only use SyncBatchNorm and DDP in distributed mode with CUDA
    if rank == 0:
        print(f"Moving model to device: {device}...")
        sys.stdout.flush()
        logger.info(f'Moving model to device: {device}')
    
    if world_size > 1 and device.type == 'cuda':
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = model.to(device)
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                                          output_device=local_rank, find_unused_parameters=True)
        if rank == 0:
            print("Model wrapped with DistributedDataParallel")
            sys.stdout.flush()
    else:
        model = model.to(device)
        if rank == 0:
            print("Model moved to device successfully")
            sys.stdout.flush()
    
    # Setup teacher model for knowledge distillation
    teacher_model = None
    if args.use_distillation:
        if not args.teacher_checkpoint:
            raise ValueError("--teacher-checkpoint is required when --use-distillation is enabled")
        
        if rank == 0:
            logger.info('Setting up teacher model for knowledge distillation...')
        
        # Create teacher model (without camera intrinsics, same type as student)
        teacher_kwargs = {**model_configs[args.encoder], 'use_camera_intrinsics': False, 'cam_token_inject_layer': None}
        if is_metric:
            if args.max_depth != 20.0:
                teacher_kwargs['max_depth'] = args.max_depth
            teacher_model = DepthAnythingV2Metric(**teacher_kwargs)
        else:
            TeacherBasicClass = get_basic_depth_anything_v2()
            teacher_model = TeacherBasicClass(**teacher_kwargs)
        
        # Load teacher checkpoint
        if not os.path.isabs(args.teacher_checkpoint):
            teacher_checkpoint_path = os.path.join(project_root, args.teacher_checkpoint)
            if not os.path.exists(teacher_checkpoint_path):
                # Try relative to model root checkpoints
                model_root = os.path.join(project_root, 'models', 'raw_models', 'DepthAnythingV2-revised')
                teacher_checkpoint_path = os.path.join(model_root, 'checkpoints', os.path.basename(args.teacher_checkpoint))
            if not os.path.exists(teacher_checkpoint_path):
                teacher_checkpoint_path = os.path.join(_metric_depth_path, 'checkpoints', os.path.basename(args.teacher_checkpoint))
            if not os.path.exists(teacher_checkpoint_path):
                teacher_checkpoint_path = args.teacher_checkpoint
        else:
            teacher_checkpoint_path = args.teacher_checkpoint
        
        teacher_checkpoint = torch.load(teacher_checkpoint_path, map_location='cpu')
        if isinstance(teacher_checkpoint, dict) and 'model' in teacher_checkpoint:
            teacher_state_dict = teacher_checkpoint['model']
        else:
            teacher_state_dict = teacher_checkpoint
        
        # Get teacher model state dict to check shapes
        teacher_model_state_dict = teacher_model.state_dict()
        
        # Filter out cam_encoder keys and keys with size mismatches
        teacher_filtered_dict = {}
        teacher_skipped_keys = []
        for k, v in teacher_state_dict.items():
            if 'cam_encoder' in k:
                continue  # Skip cam_encoder keys
            
            # Check if key exists in model and if shapes match
            if k in teacher_model_state_dict:
                if v.shape == teacher_model_state_dict[k].shape:
                    teacher_filtered_dict[k] = v
                else:
                    teacher_skipped_keys.append(f"{k} (checkpoint: {v.shape}, model: {teacher_model_state_dict[k].shape})")
            else:
                # Key doesn't exist in model, skip it
                teacher_skipped_keys.append(f"{k} (not in model)")
        
        teacher_model.load_state_dict(teacher_filtered_dict, strict=False)
        
        if rank == 0 and teacher_skipped_keys:
            logger.warning(f'Teacher model: Skipped {len(teacher_skipped_keys)} keys due to size mismatches')
        
        # Freeze teacher model completely
        for param in teacher_model.parameters():
            param.requires_grad = False
        teacher_model.eval()
        teacher_model = teacher_model.to(device)
        
        if rank == 0:
            logger.info(f'Teacher model loaded from {teacher_checkpoint_path} and frozen')
    
    # Setup loss function based on model type
    if is_metric:
        # Metric model: use SiLog loss (requires absolute depth values)
        criterion = SiLogLoss(lambd=args.silog_lambda).to(device)
        if rank == 0:
            if args.use_distillation:
                logger.info(f'Using SiLog loss (lambda={args.silog_lambda}) with teacher-student knowledge distillation')
            else:
                logger.info(f'Using standard SiLog loss (metric model, lambda={args.silog_lambda})')
    else:
        # Basic model: use scale-shift invariant loss (handles relative depth)
        criterion = ScaleShiftInvariantLoss(alpha=0.5).to(device)
        if rank == 0:
            logger.info('Using Scale-Shift Invariant loss (basic model)')

    if rank == 0:
        print("Starting training...")
        print("=" * 80)
        sys.stdout.flush()
    
    # Setup optimizer with different learning rates
    # Only include parameters that require gradients
    trainable_params = [param for param in model.parameters() if param.requires_grad]

    head_lr_mult = args.head_lr_multiplier

    lora_lr_mult = args.lora_lr_multiplier if args.lora_lr_multiplier is not None else head_lr_mult

    if freeze_dinov2:
        # DINOv2 is frozen, so only optimize depth_head and cam_encoder
        # (group 0), plus the LoRA weights in their own group 1 when enabled
        named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        param_groups = [{'params': [p for n, p in named_trainable if not is_lora_param(n)],
                         'lr': args.lr * head_lr_mult}]
        if use_lora:
            param_groups.append({'params': [p for n, p in named_trainable if is_lora_param(n)],
                                 'lr': args.lr * lora_lr_mult})
            if rank == 0:
                logger.info(f'LoRA learning rate: {args.lr * lora_lr_mult:.7f} (multiplier: {lora_lr_mult})')
        optimizer = AdamW(
            param_groups,
            lr=args.lr * head_lr_mult, betas=(0.9, 0.999), weight_decay=0.01
        )
        if rank == 0:
            logger.info(f'Optimizer: Only training depth_head and cam_encoder (DINOv2 frozen)')
            logger.info(f'Learning rate: {args.lr * head_lr_mult:.7f} (base: {args.lr}, multiplier: {head_lr_mult})')
    else:
        # DINOv2 is trainable, use different LRs
        pretrained_params = [param for name, param in model.named_parameters()
                            if 'pretrained' in name and param.requires_grad]
        other_params = [param for name, param in model.named_parameters()
                       if 'pretrained' not in name and param.requires_grad]

        optimizer = AdamW([
            {'params': pretrained_params, 'lr': args.lr},
            {'params': other_params, 'lr': args.lr * head_lr_mult}
        ], lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)

        if rank == 0:
            logger.info(f'Optimizer: Training all components with different LRs')
            logger.info(f'Pretrained LR: {args.lr:.7f}, Head/CamEnc LR: {args.lr * head_lr_mult:.7f}')
    
    total_iters = args.epochs * len(trainloader)
    warmup_iters = args.warmup_epochs * len(trainloader)

    previous_best = {'d1': 0, 'd2': 0, 'd3': 0, 'abs_rel': 100, 'sq_rel': 100, 'rmse': 100, 'rmse_log': 100, 'log10': 100, 'silog': 100}

    # Re-seed the python-random flip stream after model construction: the
    # revised model's cam-encoder init consumes RNG the base model doesn't,
    # so without this the paired runs' flip decisions would diverge.
    if args.seed is not None:
        random.seed(args.seed)

    for epoch in range(args.epochs):
        if rank == 0:
            logger.info('===========> Epoch: {:}/{:}, d1: {:.3f}, d2: {:.3f}, d3: {:.3f}'.format(epoch, args.epochs, previous_best['d1'], previous_best['d2'], previous_best['d3']))
            logger.info('===========> Epoch: {:}/{:}, abs_rel: {:.3f}, sq_rel: {:.3f}, rmse: {:.3f}, rmse_log: {:.3f}, '
                        'log10: {:.3f}, silog: {:.3f}'.format(
                            epoch, args.epochs, previous_best['abs_rel'], previous_best['sq_rel'], previous_best['rmse'], 
                            previous_best['rmse_log'], previous_best['log10'], previous_best['silog']))
        
        if md_sampler is not None:
            md_sampler.set_epoch(epoch)
        elif world_size > 1 and hasattr(trainloader, 'sampler') and hasattr(trainloader.sampler, 'set_epoch'):
            trainloader.sampler.set_epoch(epoch + 1)
        
        model.train()
        total_loss = 0

        for i, sample in enumerate(trainloader):
            # Only zero gradients at the start of accumulation
            if i % args.accumulate_grad == 0:
                optimizer.zero_grad()

            img, depth, valid_mask = sample['image'].to(device), sample['depth'].to(device), sample['valid_mask'].to(device)

            # Bug 1+2 fix: load intrinsics and original size BEFORE the flip so we can
            # update cx correctly, and pass the original (pre-resize) image dimensions to
            # the camera encoder so its normalisation (fx/W, cx/W …) matches inference.
            intrinsics = sample.get('intrinsics', None)
            if intrinsics is not None:
                intrinsics = intrinsics.to(device)

            original_size = sample.get('original_size', None)
            if original_size is not None:
                original_size = original_size.to(device)  # (B, 2)  [H, W]

            # (--multidomain flips per sample inside the dataset, with cx mirrored)
            if not args.multidomain and random.random() < 0.5:
                img = img.flip(-1)
                depth = depth.flip(-1)
                valid_mask = valid_mask.flip(-1)
                # Bug 2 fix: horizontal flip mirrors the principal point.
                # cx_new = original_width - cx  (intrinsics are still at original resolution)
                if intrinsics is not None and original_size is not None:
                    intrinsics = intrinsics.clone()
                    original_w = original_size[:, 1].float()  # (B,)
                    intrinsics[:, 0, 2] = original_w - intrinsics[:, 0, 2]

            # Bug 1 fix: use the original image dimensions (matching the intrinsics'
            # resolution) so the camera encoder's normalisation is consistent with
            # inference. Passed per sample ((B, 2) tensor): mixed-domain batches hold
            # images whose intrinsics refer to different image sizes.
            if original_size is not None:
                image_size_for_cam = original_size
            else:
                image_size_for_cam = (img.shape[-2], img.shape[-1])

            # Teacher prediction (without intrinsics) for knowledge distillation
            # DepthAnythingV2 handles knowledge distillation internally
            if args.use_distillation and teacher_model is not None:
                with torch.no_grad():
                    teacher_pred = teacher_model(img, intrinsics=None, image_size=image_size_for_cam)
            else:
                teacher_pred = None

            # Student prediction (with intrinsics)
            # Note: If teacher_pred is needed, it should be passed to model.forward()
            # or handled by the model architecture itself
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
                pred = model(img, intrinsics=intrinsics, image_size=image_size_for_cam)
            pred = pred.float()
            if args.canonical_focal:
                # the window was resized so its short side is args.img_size
                pred = pred * canonical_scale(intrinsics, original_size.float(), args.img_size,
                                              args.canonical_focal)

            # Standard loss - DepthAnythingV2 handles knowledge distillation internally
            valid_depth_mask = (valid_mask == 1) & (depth >= args.min_depth) & (depth <= args.max_depth)
            if is_metric:
                loss = criterion(pred, depth, valid_depth_mask)
            else:
                # Basic model outputs disparity (inverse depth) — train in that
                # space. Training against direct depth inverts the relationship:
                # the SSI loss's positive-scale clamp and its unaligned gradient
                # term then drive the ReLU head to constant zero (observed as
                # the vitl collapse; vits only escaped by re-learning depth).
                target_disp = 1.0 / depth.clamp(min=args.min_depth)
                loss = criterion(pred, target_disp, valid_depth_mask)

            # Scale loss for gradient accumulation
            loss = loss / args.accumulate_grad
            loss.backward()

            # Only step optimizer and clip gradients after accumulating enough steps
            if (i + 1) % args.accumulate_grad == 0 or (i + 1) == len(trainloader):
                # Gradient clipping for stability
                if args.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                optimizer.step()

            total_loss += loss.item() * args.accumulate_grad

            iters = epoch * len(trainloader) + i

            # Calculate learning rate with warmup
            if iters < warmup_iters:
                # Linear warmup
                lr = args.lr * (iters / warmup_iters)
            else:
                # Polynomial decay after warmup
                lr = args.lr * (1 - (iters - warmup_iters) / (total_iters - warmup_iters)) ** 0.9

            # Update learning rates for all parameter groups (only when optimizer.step() is called)
            if (i + 1) % args.accumulate_grad == 0 or (i + 1) == len(trainloader):
                if freeze_dinov2:
                    # Only one group (depth_head + cam_encoder)
                    optimizer.param_groups[0]["lr"] = lr * head_lr_mult
                    if use_lora:
                        optimizer.param_groups[1]["lr"] = lr * lora_lr_mult
                else:
                    # Two groups (pretrained + others)
                    optimizer.param_groups[0]["lr"] = lr
                    optimizer.param_groups[1]["lr"] = lr * head_lr_mult
            
            if rank == 0 and writer is not None:
                writer.add_scalar('train/loss', loss.item(), iters)
                # Log learning rate
                if freeze_dinov2:
                    writer.add_scalar('train/learning_rate', optimizer.param_groups[0]['lr'], iters)
                    if use_lora:
                        writer.add_scalar('train/learning_rate_lora', optimizer.param_groups[1]['lr'], iters)
                else:
                    writer.add_scalar('train/learning_rate_pretrained', optimizer.param_groups[0]['lr'], iters)
                    writer.add_scalar('train/learning_rate_others', optimizer.param_groups[1]['lr'], iters)
            
            if rank == 0 and i % 100 == 0:
                logger.info('Iter: {}/{}, LR: {:.7f}, Loss: {:.3f}'.format(i, len(trainloader), optimizer.param_groups[0]['lr'], loss.item()))

            # Test mode: save best.pth and latest.pth every N iterations for early sanity checks
            if args.test and rank == 0 and (i + 1) % args.test_save_every == 0:
                os.makedirs(save_path, exist_ok=True)
                # LoRA updates are folded into the backbone weights (plain DA2 key layout)
                model_state_dict = merged_state_dict(model.module if hasattr(model, 'module') else model)
                checkpoint = {
                    'model': model_state_dict,
                    'optimizer': optimizer.state_dict(),
                    'epoch': epoch,
                    'iteration': iters,
                    'previous_best': previous_best,
                    'config': {
                        'model_variant': args.model_variant,
                        'encoder': args.encoder,
                        'max_depth': args.max_depth,
                        'use_camera_intrinsics': args.use_camera_intrinsics,
                        'cam_token_inject_layer': args.cam_token_inject_layer,
                        'cam_features': args.cam_features,
                    'cam_encoder_arch': args.cam_encoder,
                        'model_type': args.model_type,
                        'basic_target_space': None if is_metric else 'disparity',
                        'focal_jitter': args.focal_jitter,
                        'silog_lambda': args.silog_lambda,
                        'seed': args.seed,
                        'multidomain': args.multidomain,
                        'zoom_max': args.zoom_max,
                        'aspect_max': args.aspect_max,
                        'res_jitter': args.res_jitter,
                        'canonical_focal': args.canonical_focal,
                        'jpeg_aug': args.jpeg_aug,
                        'photo_aug': args.photo_aug,
                        'kitti_rgb': args.kitti_rgb,
                        'lora': lora_config,
                    }
                }
                for ckpt_name in ['latest.pth', 'best.pth']:
                    ckpt_path = os.path.join(save_path, ckpt_name)
                    try:
                        temp_path = ckpt_path + '.tmp'
                        torch.save(checkpoint, temp_path)
                        os.replace(temp_path, ckpt_path)
                        logger.info(f'[--test] Checkpoint saved: {ckpt_path} (iter {iters})')
                    except Exception as e:
                        logger.error(f'Failed to save {ckpt_name}: {e}')
        
        # Log average training loss per epoch
        if rank == 0 and writer is not None:
            avg_train_loss = total_loss / len(trainloader)
            writer.add_scalar('train/avg_loss_per_epoch', avg_train_loss, epoch)
        
        model.eval()
        
        results = {'d1': torch.tensor([0.0]).to(device), 'd2': torch.tensor([0.0]).to(device), 'd3': torch.tensor([0.0]).to(device), 
                   'abs_rel': torch.tensor([0.0]).to(device), 'sq_rel': torch.tensor([0.0]).to(device), 'rmse': torch.tensor([0.0]).to(device), 
                   'rmse_log': torch.tensor([0.0]).to(device), 'log10': torch.tensor([0.0]).to(device), 'silog': torch.tensor([0.0]).to(device)}
        nsamples = torch.tensor([0.0]).to(device)
        
        # Store first validation sample for visualization
        first_val_sample = None
        first_val_pred = None
        domain_results = {}

        for i, sample in enumerate(valloader):
            
            img, depth, valid_mask = sample['image'].to(device).float(), sample['depth'].to(device)[0], sample['valid_mask'].to(device)[0]
            
            # Bug 1 fix: use original image size for the camera encoder's normalisation
            intrinsics = sample.get('intrinsics', None)
            if intrinsics is not None:
                intrinsics = intrinsics.to(device)
            
            original_size = sample.get('original_size', None)
            if original_size is not None:
                original_size = original_size.to(device)
                image_size_for_cam = original_size
            else:
                image_size_for_cam = (img.shape[-2], img.shape[-1])

            with torch.no_grad():
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.amp):
                    pred = model(img, intrinsics=intrinsics, image_size=image_size_for_cam)
                pred = pred.float()
                if args.canonical_focal:
                    pred = pred * canonical_scale(intrinsics, original_size.float(),
                                                  min(img.shape[-2:]), args.canonical_focal)
                # Handle both 3D (B, H, W) and 4D (B, 1, H, W) model outputs
                if pred.dim() == 4:
                    # Already has channel dimension, just interpolate and take first sample
                    pred = F.interpolate(pred, depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]
                else:
                    # 3D output (B, H, W), add channel dim for interpolation
                    pred = F.interpolate(pred[:, None], depth.shape[-2:], mode='bilinear', align_corners=True)[0, 0]
            
            # Ensure valid_mask is boolean and matches depth constraints
            valid_mask = valid_mask.bool() & (depth >= args.min_depth) & (depth <= args.max_depth)
            
            # Verify shapes match before indexing
            if pred.shape != valid_mask.shape:
                if rank == 0 and i == 0:
                    logger.warning(f'Shape mismatch: pred={pred.shape}, valid_mask={valid_mask.shape}, depth={depth.shape}')
                continue
            
            if valid_mask.sum() < 10:
                continue
            
            # Store first validation sample for visualization
            if first_val_sample is None and rank == 0:
                first_val_sample = {
                    'image': img[0].cpu(),
                    'depth': depth.cpu(),
                    'pred': pred.cpu(),
                    'valid_mask': valid_mask.cpu()
                }
                first_val_pred = pred.cpu()
            
            # Use appropriate evaluation function based on model type
            if is_metric:
                cur_results = eval_depth(pred[valid_mask], depth[valid_mask])
            else:
                # Basic model outputs disparity: align to inverse GT, invert to
                # depth, clip to the eval range, then compute standard metrics
                # (mirrors evaluate_paper.py's protocol for inverse-depth models).
                pv, dv = pred[valid_mask], depth[valid_mask]
                inv_gt = 1.0 / dv.clamp(min=1e-6)
                s, t = compute_scale_and_shift(pv, inv_gt)
                depth_pred = 1.0 / (s * pv + t).clamp(min=1e-6)
                depth_pred = depth_pred.clamp(min=args.min_depth, max=args.max_depth)
                cur_results = eval_depth(depth_pred, dv)

            for k in results.keys():
                if k in cur_results:
                    results[k] += cur_results[k]
            nsamples += 1
            if 'domain' in sample:
                dom = int(sample['domain'][0])
                acc = domain_results.setdefault(dom, {'abs_rel': 0.0, 'd1': 0.0, 'rmse': 0.0, 'n': 0})
                for k in ('abs_rel', 'd1', 'rmse'):
                    acc[k] += float(cur_results[k])
                acc['n'] += 1

        if world_size > 1 and device.type == 'cuda':
            torch.distributed.barrier()
            for k in results.keys():
                dist.reduce(results[k], dst=0)
            dist.reduce(nsamples, dst=0)

        if rank == 0:
            logger.info('==========================================================================================')
            # Handle case where no valid samples were found
            if nsamples.item() == 0:
                logger.warning('No valid validation samples found! Skipping metrics computation.')
                logger.info('==========================================================================================')
                print()
            else:
                logger.info('{:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}, {:>8}'.format(*tuple(results.keys())))
                logger.info('{:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}, {:8.3f}'.format(*tuple([(v / nsamples).item() for v in results.values()])))
                for dom, acc in sorted(domain_results.items()):
                    dname = md_names[dom] if args.multidomain else str(dom)
                    logger.info(f"  val[{dname}] n={acc['n']} abs_rel={acc['abs_rel'] / acc['n']:.4f} "
                                f"d1={acc['d1'] / acc['n']:.4f} rmse={acc['rmse'] / acc['n']:.4f}")
                    if writer is not None:
                        writer.add_scalar(f'eval_{dname}/abs_rel', acc['abs_rel'] / acc['n'], epoch)
                        writer.add_scalar(f'eval_{dname}/d1', acc['d1'] / acc['n'], epoch)
                logger.info('==========================================================================================')
                print()
            
            if writer is not None and nsamples.item() > 0:
                for name, metric in results.items():
                    writer.add_scalar(f'eval/{name}', (metric / nsamples).item(), epoch)

                # Log sample depth predictions as images (every 5 epochs to save space)
                if first_val_sample is not None and epoch % 5 == 0:
                    import matplotlib.pyplot as plt
                    import matplotlib
                    matplotlib.use('Agg')  # Non-interactive backend
                    
                    # Normalize images for visualization
                    img_viz = first_val_sample['image']
                    depth_gt_viz = first_val_sample['depth']
                    depth_pred_viz = first_val_sample['pred']
                    valid_mask_viz = first_val_sample['valid_mask']
                    
                    # Convert to numpy and normalize
                    img_np = img_viz.permute(1, 2, 0).numpy()
                    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
                    
                    depth_gt_np = depth_gt_viz.numpy()
                    depth_pred_np = depth_pred_viz.numpy()
                    valid_mask_np = valid_mask_viz.numpy()
                    
                    # Normalize depth maps for visualization (only using valid pixels)
                    if valid_mask_np.sum() > 0:
                        depth_gt_valid = depth_gt_np[valid_mask_np]
                        depth_pred_valid = depth_pred_np[valid_mask_np]
                        depth_gt_min, depth_gt_max = depth_gt_valid.min(), depth_gt_valid.max()
                        depth_pred_min, depth_pred_max = depth_pred_valid.min(), depth_pred_valid.max()
                        
                        depth_gt_norm = (depth_gt_np - depth_gt_min) / (depth_gt_max - depth_gt_min + 1e-8)
                        depth_pred_norm = (depth_pred_np - depth_pred_min) / (depth_pred_max - depth_pred_min + 1e-8)
                    else:
                        # Fallback if no valid pixels
                        depth_gt_norm = depth_gt_np / (depth_gt_np.max() + 1e-8)
                        depth_pred_norm = depth_pred_np / (depth_pred_np.max() + 1e-8)
                    
                    # Create figure with subplots
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    axes[0].imshow(img_np)
                    axes[0].set_title('Input Image')
                    axes[0].axis('off')
                    
                    axes[1].imshow(depth_gt_norm, cmap='jet')
                    axes[1].set_title('Ground Truth Depth')
                    axes[1].axis('off')
                    
                    axes[2].imshow(depth_pred_norm, cmap='jet')
                    axes[2].set_title('Predicted Depth')
                    axes[2].axis('off')
                    
                    plt.tight_layout()
                    
                    # Convert figure to image tensor for TensorBoard
                    # Use BytesIO approach for maximum compatibility across matplotlib versions
                    import io
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
                    buf.seek(0)
                    from PIL import Image
                    img = Image.open(buf)
                    img_array = np.array(img)
                    buf.close()
                    plt.close(fig)
                    
                    # Convert to tensor and add to TensorBoard (PIL returns RGB, convert to CHW)
                    if len(img_array.shape) == 3:
                        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).float() / 255.0
                    else:
                        # Grayscale, convert to RGB
                        img_tensor = torch.from_numpy(img_array).unsqueeze(0).repeat(3, 1, 1).float() / 255.0
                    writer.add_image('eval/sample_prediction', img_tensor, epoch)
        
        # Track if this epoch improved any metric (only if we have valid samples)
        improved = False
        if args.multidomain and domain_results:
            # one criterion: mean over domains of per-domain AbsRel
            dom_absrel = float(np.mean([a['abs_rel'] / a['n'] for a in domain_results.values()]))
            improved = dom_absrel < previous_best.get('domain_mean_abs_rel', float('inf'))
            if improved:
                previous_best['domain_mean_abs_rel'] = dom_absrel
            if rank == 0:
                logger.info(f'domain-mean val abs_rel: {dom_absrel:.4f} (best '
                            f'{previous_best["domain_mean_abs_rel"]:.4f})')
        elif nsamples.item() > 0:
            for k in results.keys():
                current_value = (results[k] / nsamples).item()
                if k in ['d1', 'd2', 'd3']:
                    if current_value > previous_best[k]:
                        improved = True
                        previous_best[k] = current_value
                else:
                    if current_value < previous_best[k]:
                        improved = True
                        previous_best[k] = current_value
        else:
            # No valid validation samples: treat first epoch as improved so we always save at least one checkpoint
            improved = (epoch == 0)
        
        if rank == 0:
            # Ensure save directory exists (in case it was removed)
            os.makedirs(save_path, exist_ok=True)
            # Extract model state dict (handle DDP wrapper)
            # LoRA updates are folded into the backbone weights (plain DA2 key layout)
            model_state_dict = merged_state_dict(model.module if hasattr(model, 'module') else model)
            
            checkpoint = {
                'model': model_state_dict,
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'previous_best': previous_best,
                # Save model configuration for proper loading
                'config': {
                    'model_variant': args.model_variant,
                    'encoder': args.encoder,
                    'max_depth': args.max_depth,
                    'use_camera_intrinsics': args.use_camera_intrinsics,
                    'cam_token_inject_layer': args.cam_token_inject_layer,
                    'cam_features': args.cam_features,
                    'cam_encoder_arch': args.cam_encoder,
                    'model_type': args.model_type,
                    'basic_target_space': None if is_metric else 'disparity',
                    'focal_jitter': args.focal_jitter,
                    'silog_lambda': args.silog_lambda,
                    'seed': args.seed,
                    'multidomain': args.multidomain,
                    'zoom_max': args.zoom_max,
                    'aspect_max': args.aspect_max,
                    'res_jitter': args.res_jitter,
                        'canonical_focal': args.canonical_focal,
                        'jpeg_aug': args.jpeg_aug,
                        'photo_aug': args.photo_aug,
                        'lora': lora_config,
                }
            }

            # Always save latest checkpoint
            latest_path = os.path.join(save_path, 'latest.pth')
            try:
                temp_path = latest_path + '.tmp'
                torch.save(checkpoint, temp_path)
                os.replace(temp_path, latest_path)
                logger.info(f'Checkpoint saved: {latest_path}')
            except Exception as e:
                logger.error(f'Failed to save latest.pth to {latest_path}: {e}')
                raise
            
            # Save best checkpoint if metrics improved
            if improved:
                best_path = os.path.join(save_path, 'best.pth')
                try:
                    temp_path = best_path + '.tmp'
                    torch.save(checkpoint, temp_path)
                    os.replace(temp_path, best_path)
                    logger.info(f'Best checkpoint saved: {best_path}')
                    logger.info(f'New best checkpoint saved! Metrics: {previous_best}')
                except Exception as e:
                    logger.error(f'Failed to save best.pth to {best_path}: {e}')
    
    # After training completes, close TensorBoard writer so all data is flushed
    if rank == 0 and writer is not None:
        writer.close()
        logger.info('TensorBoard writer closed. Training completed.')


if __name__ == '__main__':
    main()
