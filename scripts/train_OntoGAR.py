"""Train OntoGAR."""
import faulthandler
import os
import sys
import tempfile
from pathlib import Path
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import hydra
import pytorch_lightning as pl
import torch
from datasets import load_from_disk
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from OntoGAR.data.dataset import PreprocessedProteinGODataset, collate_batch
from OntoGAR.data.preprocessing_utils import load_preprocessing_artifacts_with_ontology, validate_preprocessed_dataset_contract
from OntoGAR.models.OntoGAR_lightning import LightningOntoGAR, Stage1LightningOntoGAR

def _configure_cuda_runtime(cfg: DictConfig) -> None:
    """Bound native CUDA caches and optionally select a safer SDPA backend.

    PCRR groups proteins by their unpadded length and runs one real FFT for
    each group.  Real-world batches can therefore create hundreds of distinct
    cuFFT plans.  PyTorch's large default plan cache may retain enough native
    workspace to destabilize a long run, so keep only a small working set.
    """
    if not torch.cuda.is_available():
        return
    pytorch_cfg = cfg.get('pytorch', {})
    cache_size = int(pytorch_cfg.get('cufft_plan_cache_size', 32))
    if cache_size < 0:
        raise ValueError('pytorch.cufft_plan_cache_size must be non-negative.')
    plan_cache = getattr(torch.backends.cuda, 'cufft_plan_cache', None)
    if plan_cache is not None:
        plan_cache.max_size = cache_size
    sdpa_backend = str(pytorch_cfg.get('sdpa_backend', 'auto')).lower()
    if sdpa_backend not in {'auto', 'math'}:
        raise ValueError("pytorch.sdpa_backend must be 'auto' or 'math'.")
    if sdpa_backend == 'math':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        enable_cudnn_sdp = getattr(torch.backends.cuda, 'enable_cudnn_sdp', None)
        if enable_cudnn_sdp is not None:
            enable_cudnn_sdp(False)
    print(f'CUDA runtime configured | cufft_plan_cache_size={cache_size} | sdpa_backend={sdpa_backend}')

def _resolve_checkpoint_path(path_value, original_cwd):
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.is_absolute():
        path = Path(original_cwd) / path
    return str(path)

def _load_stage_initialization(lightning_model, checkpoint_path):
    """Load weights for a new stage without carrying optimizer state."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    from OntoGAR.utils.fusion_strength import stage_initialization_fusion_state
    state_dict, fusion_conversion = stage_initialization_fusion_state(lightning_model.model.pcrr_head, checkpoint)
    lightning_model.fusion_strength_initialization = dict(source_checkpoint=str(checkpoint_path), source_training_stage=checkpoint.get('ontogar_training_stage'), conversion=fusion_conversion)
    if fusion_conversion is not None:
        print(f'Fusion-strength initialization: {fusion_conversion}', flush=True)
    has_pcrr = any((key.startswith('model.pcrr_head.') for key in state_dict))
    try:
        load_result = lightning_model.load_state_dict(state_dict, strict=False)
    except RuntimeError as error:
        raise RuntimeError('Stage initialization failed because checkpoint tensor shapes do not match the configured model. In particular, a legacy 48-wide PCRR checkpoint cannot initialize a 384-wide PCRR; use an OGAD-only checkpoint or match graph_reasoning_state_dim. Only the explicit scalar-to-MF/BP/CC fusion conversion is allowed.') from error
    allowed_missing_prefixes = ['model.esm.']
    allowed_missing_exact = set()
    if not has_pcrr:
        allowed_missing_prefixes.append('model.pcrr_head.')
        allowed_missing_exact.add('model.graph_node_embedding_initialized')
    unexpected = list(load_result.unexpected_keys)
    shared_missing = [key for key in load_result.missing_keys if key not in allowed_missing_exact and (not any((key.startswith(prefix) for prefix in allowed_missing_prefixes)))]
    if shared_missing or unexpected:
        raise RuntimeError(f'Stage checkpoint is not architecture-compatible: shared_missing={shared_missing[:32]}, unexpected={unexpected[:32]}.')
    if not has_pcrr:
        lightning_model.model.initialize_graph_node_embeddings_from_tokens(force=True)
        with torch.no_grad():
            lightning_model.model.pcrr_head.logit_scale.zero_()
        lightning_model.model.pcrr_head.reset_fusion_gate()
    lightning_model.model.pcrr_head.project_fusion_parameters_()
    del checkpoint
    print(f'Initialized new stage from {checkpoint_path} | source_contains_pcrr={has_pcrr}')

@hydra.main(version_base='1.3', config_path='../configs/experiment', config_name='stage3_fusion')
def train(cfg: DictConfig) -> None:
    faulthandler.enable(all_threads=True)
    original_cwd = hydra.utils.get_original_cwd()
    os.environ.setdefault('WANDB_DIR', tempfile.gettempdir())
    pl.seed_everything(int(cfg.seed), workers=True)
    torch.set_float32_matmul_precision(str(cfg.pytorch.get('matmul_precision', 'medium')))
    if bool(cfg.pytorch.get('enable_tf32', True)) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    _configure_cuda_runtime(cfg)
    preprocessed_path = Path(str(cfg.data.preprocessed_path))
    if not preprocessed_path.is_absolute():
        preprocessed_path = Path(original_cwd) / preprocessed_path
    dataset = load_from_disk(str(preprocessed_path / 'dataset'))
    artifacts_dir = preprocessed_path / 'artifacts'
    tokenizer, _, tokenizer_info, ontology_resources = load_preprocessing_artifacts_with_ontology(artifacts_dir, ontology_resources_filename=cfg.data.get('ontology_resources_file'), expected_use_lvl_token=bool(cfg.preprocess.use_lvl_token), expected_max_go_levels=int(cfg.model.max_go_levels), expected_lvl_token=str(cfg.preprocess.lvl_token), expected_depth_column=str(cfg.preprocess.depth_column), expected_lvl_overflow_policy=str(cfg.preprocess.lvl_overflow_policy), expected_embed_model_path=str(cfg.model.embed_model_path))
    validate_preprocessed_dataset_contract(dataset, tokenizer_info)
    use_lvl_token = bool(tokenizer_info.get('use_lvl_token', False))
    train_dataset = PreprocessedProteinGODataset(dataset['train'], use_lvl_token=use_lvl_token)
    val_dataset = PreprocessedProteinGODataset(dataset['validation'], use_lvl_token=use_lvl_token)
    test_dataset = PreprocessedProteinGODataset(dataset['test'], use_lvl_token=use_lvl_token)
    num_workers = int(cfg.data.num_workers)
    loader_kwargs = dict(batch_size=int(cfg.data.batch_size), collate_fn=collate_batch, num_workers=num_workers, pin_memory=bool(cfg.data.pin_memory))
    if num_workers > 0:
        loader_kwargs.update(persistent_workers=bool(cfg.data.persistent_workers), prefetch_factor=int(cfg.data.prefetch_factor))
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    print(f'[runtime data] path={preprocessed_path} | train_examples={len(train_dataset)} | batch_size={train_loader.batch_size} | train_batches={len(train_loader)} | accumulate_grad_batches={int(cfg.training.accumulate_grad_batches)}', flush=True)
    model_args = OmegaConf.to_container(cfg.model, resolve=True)
    model_args.update({'vocab_size': int(tokenizer_info['vocab_size']), 'pad_token_id': int(tokenizer_info['pad_token_id']), 'mf_start_token_id': int(tokenizer_info['mf_start_token_id']), 'mf_end_token_id': int(tokenizer_info['mf_end_token_id']), 'bp_start_token_id': int(tokenizer_info['bp_start_token_id']), 'bp_end_token_id': int(tokenizer_info['bp_end_token_id']), 'cc_start_token_id': int(tokenizer_info['cc_start_token_id']), 'cc_end_token_id': int(tokenizer_info['cc_end_token_id']), 'organism_vocab_size': int(tokenizer_info['organism_vocab_size']), 'lvl_token_id': tokenizer_info.get('lvl_token_id')})
    lightning_model = _model_class(cfg.training.get('stage'))(model_args=model_args, hparams=OmegaConf.to_container(cfg.training, resolve=True), tokenizer=tokenizer, ontology_resources=ontology_resources)
    del ontology_resources
    callbacks = []
    for checkpoint_cfg in cfg.get('checkpoints', []):
        checkpoint_args = OmegaConf.to_container(checkpoint_cfg, resolve=True)
        dirpath = checkpoint_args.get('dirpath')
        if dirpath and (not os.path.isabs(dirpath)):
            checkpoint_args['dirpath'] = str(Path(original_cwd) / dirpath)
        callbacks.append(ModelCheckpoint(**checkpoint_args))
    early_cfg = cfg.training.get('early_stopping')
    if early_cfg and bool(early_cfg.get('enabled', False)):
        early_args = OmegaConf.to_container(early_cfg, resolve=True)
        early_args.pop('enabled', None)
        callbacks.append(EarlyStopping(**early_args))
    logger = False
    wandb_cfg = cfg.get('InterLabelGO')
    if wandb_cfg and bool(wandb_cfg.get('enabled', False)):
        logger_args = OmegaConf.to_container(wandb_cfg, resolve=True)
        logger_args.pop('enabled', None)
        logger_args.pop('offline', None)
        logger = WandbLogger(offline=bool(wandb_cfg.get('offline', False)), **logger_args)
    trainer = pl.Trainer(min_epochs=int(cfg.training.get('min_epochs', 0)), max_epochs=int(cfg.training.max_epochs), accelerator=cfg.training.accelerator, devices=cfg.training.devices, precision=cfg.training.precision, strategy=cfg.training.strategy, accumulate_grad_batches=int(cfg.training.accumulate_grad_batches), gradient_clip_val=float(cfg.training.gradient_clip_val), check_val_every_n_epoch=int(cfg.training.check_val_every_n_epoch), limit_val_batches=cfg.training.limit_val_batches, num_sanity_val_steps=int(cfg.training.num_sanity_val_steps), log_every_n_steps=int(cfg.training.log_every_n_steps), enable_progress_bar=bool(cfg.training.enable_progress_bar), callbacks=callbacks, logger=logger)
    initialization_cfg = cfg.get('initialization', {})
    initialization_path = _resolve_checkpoint_path(initialization_cfg.get('checkpoint_path'), original_cwd)
    resume_path = _resolve_checkpoint_path(cfg.resume.get('checkpoint_path'), original_cwd)
    if initialization_path and resume_path:
        raise ValueError('Set only one of initialization.checkpoint_path (new stage) and resume.checkpoint_path (same-stage recovery).')
    if initialization_path:
        _load_stage_initialization(lightning_model, initialization_path)
    trainer.fit(lightning_model, train_loader, val_loader, ckpt_path=resume_path)
    if bool(cfg.training.get('test_after_fit', True)):
        trainer.test(lightning_model, test_loader, ckpt_path='best')

def _model_class(stage):
    if stage == 'ogad': return Stage1LightningOntoGAR
    if stage in ('pcrr_retrieval', 'pcrr_fusion_calibration', 'fusion_finetune'): return LightningOntoGAR
    raise ValueError('Unsupported training stage: '+str(stage))

def _train_all_stages():
    import argparse, subprocess
    parser=argparse.ArgumentParser(description='Train OntoGAR four stages using this single trainer')
    parser.add_argument('--all-stages',action='store_true');parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--dry-run',action='store_true');parser.add_argument('--preprocessed',type=Path)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1];out=args.output.resolve()
    if args.workers<0:parser.error('workers must be nonnegative')
    out.mkdir(parents=True,exist_ok=False)
    stages=['stage1_ogad','stage2a_retrieval','stage2b_calibration','stage3_fusion'];previous=None
    for stage in stages:
        destination=out/stage;configs=destination/'config';configs.mkdir(parents=True)
        cfg=OmegaConf.load(root/'configs/experiment'/f'{stage}.yaml')
        cfg.model.embed_model_path=str(root/'artifacts/pretrained/esm2_t33_650M_UR50D')
        cfg.data.preprocessed_path=str(args.preprocessed.resolve() if args.preprocessed else root/'artifacts/preprocessed/data_InterLabel')
        cfg.data.num_workers=args.workers;cfg.data.persistent_workers=bool(args.workers)
        cfg.eval.ontology=str(root/'data/go-basic.obo');cfg.eval.ia_file=str(root/'data/IA.txt')
        cfg.initialization.checkpoint_path=str(previous) if previous else None
        cfg.resume.checkpoint_path=None
        for entry in cfg.checkpoints:entry.dirpath=str(destination/('best' if entry.get('monitor') else 'last'))
        OmegaConf.save(cfg,configs/'training.yaml')
        if args.dry_run:
            print('DRY RUN',stage,'class='+_model_class(cfg.training.stage).__name__,'initialization='+str(cfg.initialization.checkpoint_path))
            previous=destination/'best/PREVIOUS_STAGE_BEST.ckpt';continue
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--config-path',str(configs),
            '--config-name','training',"hydra.run.dir='"+(destination/'logs').as_posix()+"'"],cwd=root,check=True)
        best=list((destination/'best').glob('*.ckpt'))
        if len(best)!=1:raise ValueError('Expected exactly one best checkpoint: '+str(destination/'best'))
        previous=best[0]

if __name__ == '__main__':
    if '--all-stages' in sys.argv: _train_all_stages()
    else: train()
