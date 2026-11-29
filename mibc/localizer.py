"""Fold localizer: one residual-encoder nnU-Net (3D full resolution) per cross-validation fold, trained on the expert
T2WI contours of the training patients and applied to all patients.
"""
import os
import random
from pathlib import Path

import numpy as np

from .common import case_name, read_json, save_json

DATASET_BASE = 940
PLANS = 'FoldTrainPlans'


def dataset_name(fold):
    return f'Dataset{DATASET_BASE+fold}_BladderFold{fold}'


def environment(work, fold, cfg):
    """nnU-Net reads its folders from environment variables; must run before nnunetv2 is imported."""
    root = Path(work)/f'localizer_{fold}'
    for key, sub in (('nnUNet_raw', 'raw'), ('nnUNet_preprocessed', 'preprocessed'), ('nnUNet_results', 'results')):
        os.environ[key] = str((root/sub).resolve())
        (root/sub).mkdir(parents=True, exist_ok=True)
    os.environ['nnUNet_compile'] = 'false'
    os.environ['nnUNet_n_proc_DA'] = str(cfg['localizer']['workers'])
    return root


def native_image(array, geometry):
    import SimpleITK as sitk
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(geometry['spacing_xyz'])
    image.SetOrigin(geometry['origin'])
    image.SetDirection(geometry['direction'])
    return image


def prepare(work, rows, fit_public, fold, cfg):
    """Export the training patients, plan and preprocess."""
    import SimpleITK as sitk
    root = environment(work, fold, cfg)
    raw = root/'raw'/dataset_name(fold)
    (raw/'imagesTr').mkdir(parents=True, exist_ok=True)
    (raw/'labelsTr').mkdir(exist_ok=True)
    for i in fit_public:
        geometry = read_json(Path(work)/f'native_t2/{case_name(i)}.json')
        array = np.load(Path(work)/f'native_t2/{case_name(i)}.npy').astype(np.float32)
        image = native_image(array, geometry)
        target = np.zeros(array.shape, np.uint8)
        for path in rows[i]['masks'].split(';'):
            mapped = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(path.strip()), image, sitk.Transform(),
                                                          sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
            assert mapped.any(), 'empty or misaligned training mask'
            target |= mapped.astype(np.uint8)
        label = sitk.GetImageFromArray(target)
        label.CopyInformation(image)
        sitk.WriteImage(image, str(raw/f'imagesTr/{case_name(i)}_0000.nii.gz'), True)
        sitk.WriteImage(label, str(raw/f'labelsTr/{case_name(i)}.nii.gz'), True)
    save_json(raw/'dataset.json', {'channel_names': {'0': 'T2'}, 'labels': {'background': 0, 'tumor': 1},
                                   'numTraining': len(fit_public), 'file_ending': '.nii.gz'})
    from nnunetv2.experiment_planning import plan_and_preprocess_api as api
    from nnunetv2.experiment_planning.experiment_planners.resencUNet_planner import ResEncUNetPlanner
    n, lc = DATASET_BASE+fold, cfg['localizer']
    api.extract_fingerprint_dataset(n, num_processes=lc['workers'], check_dataset_integrity=True, clean=True)
    _, plans = api.plan_experiment_dataset(n, experiment_planner_class=ResEncUNetPlanner,
                                           gpu_memory_target_in_gb=lc['gpu_memory_gb'], overwrite_plans_name=PLANS)
    api.preprocess_dataset(n, plans_identifier=plans, configurations=['3d_fullres'], num_processes=[lc['workers']])
    return root/'preprocessed'/dataset_name(fold)


def train(work, fit_public, fold, cfg, epochs=None):
    root = environment(work, fold, cfg)
    pre = root/'preprocessed'/dataset_name(fold)
    import torch
    from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    lc, seed = cfg['localizer'], cfg['seed']+100*fold
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(lc['workers'])
    torch.backends.cudnn.benchmark = False

    class FoldResEncTrainer(nnUNetTrainer):
        def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs = epochs or lc['epochs']
            self.num_iterations_per_epoch = lc['iterations_per_epoch']
            self.num_val_iterations_per_epoch = lc['validation_iterations']
            self.save_every = 10

        def do_split(self):
            cases = [case_name(i) for i in fit_public]
            return cases, cases[:min(16, len(cases))]

        def configure_optimizers(self):
            opt = torch.optim.SGD(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                  momentum=.99, nesterov=True)
            return opt, PolyLRScheduler(opt, self.initial_lr, lc['epochs'])

    plans = read_json(pre/f'{PLANS}.json')
    plans['continue_training'] = False
    trainer = FoldResEncTrainer(plans, '3d_fullres', 0, read_json(pre/'dataset.json'))
    trainer.run_training()
    checkpoint = Path(trainer.output_folder)/'checkpoint_final.pth'
    save_json(root/'trained.json', {'checkpoint': str(checkpoint), 'fit_indices': list(fit_public),
                                    'epochs': trainer.num_epochs})
    return checkpoint


class LocalizerPredictor:
    """Tumor probability on the native T2WI grid."""

    def __init__(self, work, fold, cfg):
        root = environment(work, fold, cfg)
        pre = root/'preprocessed'/dataset_name(fold)
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        self.torch, self.tmp = torch, root/'inference'
        self.tmp.mkdir(exist_ok=True)
        plans, dataset = PlansManager(read_json(pre/f'{PLANS}.json')), read_json(pre/'dataset.json')
        configuration, labels = plans.get_configuration('3d_fullres'), plans.get_label_manager(dataset)
        channels = determine_num_input_channels(plans, configuration, dataset)
        network = nnUNetTrainer.build_network_architecture(
            plans, configuration, channels, labels.num_segmentation_heads, enable_deep_supervision=False).cuda()
        state = torch.load(read_json(root/'trained.json')['checkpoint'], map_location='cpu', weights_only=False)
        network.load_state_dict(state['network_weights'])
        network.eval()
        self.plans = plans
        self.predictor = nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=False,
                                         perform_everything_on_device=True, device=torch.device('cuda'), verbose=False,
                                         verbose_preprocessing=False, allow_tqdm=False)
        self.predictor.manual_initialization(network, plans, configuration, [state['network_weights']], dataset,
                                             'FoldResEncTrainer', state['inference_allowed_mirroring_axes'])

    def __call__(self, native, geometry, name):
        import SimpleITK as sitk
        path = self.tmp/f'{name}_0000.nii.gz'
        sitk.WriteImage(native_image(native, geometry), str(path), True)
        image, properties = self.plans.image_reader_writer_class().read_images([str(path)])
        with self.torch.inference_mode():
            _, p = self.predictor.predict_single_npy_array(image, properties, save_or_return_probabilities=True)
        path.unlink()
        p = np.asarray(p[1], dtype=np.float32)
        assert p.shape == native.shape
        return p
