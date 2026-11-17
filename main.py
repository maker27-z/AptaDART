import os
import fsspec
import hydra
import lightning as L
import omegaconf
import rich.syntax
import rich.tree
import torch
import transformers

import dataloader
import diffusion
import utils


omegaconf.OmegaConf.register_new_resolver(
  'cwd', os.getcwd)
omegaconf.OmegaConf.register_new_resolver(
  'device_count', torch.cuda.device_count)
omegaconf.OmegaConf.register_new_resolver(
  'eval', eval)
omegaconf.OmegaConf.register_new_resolver(
  'div_up', lambda x, y: (x + y - 1) // y)

# Enable offline mode by default to prevent HF downloads
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')


def _load_from_checkpoint(config, tokenizer):
  if 'hf' in config.algo.backbone:
    return diffusion.Diffusion(
      config, tokenizer=tokenizer).to('cuda')
  
  return diffusion.Diffusion.load_from_checkpoint(
    config.eval.checkpoint_path,
    tokenizer=tokenizer,
    config=config,
    strict=False,
    weights_only=False).to('cuda')

@L.pytorch.utilities.rank_zero_only
def _print_config(
  config: omegaconf.DictConfig,
  resolve: bool = True,
  save_cfg: bool = True) -> None:
  """Prints content of DictConfig using Rich library and its tree structure.
  
  Args:
    config (DictConfig): Configuration composed by Hydra.
    resolve (bool): Whether to resolve reference fields of DictConfig.
    save_cfg (bool): Whether to save the configuration tree to a file.
  """

  style = 'dim'
  tree = rich.tree.Tree('CONFIG', style=style, guide_style=style)

  fields = config.keys()
  for field in fields:
    branch = tree.add(field, style=style, guide_style=style)

    config_section = config.get(field)
    branch_content = str(config_section)
    if isinstance(config_section, omegaconf.DictConfig):
      branch_content = omegaconf.OmegaConf.to_yaml(
        config_section, resolve=resolve)

    branch.add(rich.syntax.Syntax(branch_content, 'yaml'))
  rich.print(tree)
  if save_cfg:
    with fsspec.open(
      '{}/config_tree.txt'.format(
        config.checkpointing.save_dir), 'w') as fp:
      rich.print(tree, file=fp)


# @L.pytorch.utilities.rank_zero_only
# def _print_batch(train_ds, valid_ds, tokenizer, k=128):
#   for dl_type, dl in [
#     ('train', train_ds), ('valid', valid_ds)]:
#     print(f'Printing {dl_type} dataloader batch.')
#     batch = next(iter(dl))
#     print('Batch input_ids.shape', batch['input_ids'].shape)
#     first = batch['input_ids'][0, :k]
#     last = batch['input_ids'][0, -k:]
#     print(f'First {k} tokens:', tokenizer.decode(first))
#     print('ids:', first)
#     print(f'Last {k} tokens:', tokenizer.decode(last))
#     print('ids:', last)

# Clean override to avoid legacy encoding-noise comments in the previous definition.
@L.pytorch.utilities.rank_zero_only
def _print_batch(train_ds, valid_ds, tokenizer, k=128):
  for dl_type, dl in [('train', train_ds), ('valid', valid_ds)]:
    if dl is None:
      continue
    print(f'Printing {dl_type} dataloader batch.')
    batch = next(iter(dl))
    print('Batch input_ids.shape', batch['input_ids'].shape)
    
    for i in range(min(2, batch['input_ids'].size(0))):
      input_ids = batch['input_ids'][i]
      if 'attention_mask' in batch:
        input_ids = input_ids[batch['attention_mask'][i].bool()]
      first_tokens = input_ids[:k]
      last_tokens = input_ids[-k:]
      
      print(f'-- Sample {i} --')
      print(f'First {len(first_tokens)} tokens (decoded):', tokenizer.decode(first_tokens))
      print(f'First token ids:', first_tokens.tolist())
      print(f'Last {len(last_tokens)} tokens (decoded):', tokenizer.decode(last_tokens))
      print(f'Last token ids:', last_tokens.tolist())


def generate_samples(config, logger, tokenizer):
  logger.info('Generating samples.')
  model = _load_from_checkpoint(config=config,
                                tokenizer=tokenizer)
  if config.eval.disable_ema:
    logger.info('Disabling EMA.')
    model.ema = None
  text_samples = model.restore_model_and_sample(
    num_steps=config.algo.T)
  # Clean up generated samples: remove special tokens like [BOS] and [EOS].

  drop_tokens = ['[BOS]', '[EOS]', '[PAD]']
  cleaned = []
  for s in text_samples:
    t = s
    for tk in drop_tokens:
      t = t.replace(tk, '')
    cleaned.append(t)
  text_samples = cleaned
  # Save samples to .txt for evaluation
  txt_path = f"{config.sampling.logdir}.txt"
  with fsspec.open(txt_path, 'w') as f:
    for s in text_samples:
      f.write(s + "\n")
  return text_samples

def _ppl_eval(config, logger, tokenizer):
  logger.info('Starting Eval.')
  model = _load_from_checkpoint(config=config,
                                tokenizer=tokenizer)

  if config.eval.disable_ema:
    logger.info('Disabling EMA.')
    model.ema = None

  tb_logger = None
  try:
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401
    tb_logger = L.pytorch.loggers.TensorBoardLogger(
      save_dir=os.getcwd(),
      name='tb_logs')
  except Exception:
    tb_logger = L.pytorch.loggers.CSVLogger(
      save_dir=os.getcwd(),
      name='csv_logs')
  callbacks = []
  if 'callbacks' in config:
    for _, callback in config.callbacks.items():
      callbacks.append(hydra.utils.instantiate(callback))
  seed = config.seed
  trainer = hydra.utils.instantiate(
    config.trainer,
    default_root_dir=os.getcwd(),
    callbacks=callbacks,
    strategy=hydra.utils.instantiate(config.strategy),
    logger=tb_logger)
  L.seed_everything(seed)
  config.seed = seed
  #change
  _, valid_ds = dataloader.get_dataloaders(
    config, tokenizer, skip_train=True, valid_seed=seed)
  trainer.validate(model, valid_ds)

def _train(config, logger, tokenizer):
  logger.info('Starting Training.')
  tb_logger = None
  try:
    from torch.utils.tensorboard import SummaryWriter  # noqa: F401
    tb_logger = L.pytorch.loggers.TensorBoardLogger(
      save_dir=os.getcwd(),
      name='tb_logs')
  except Exception:
    tb_logger = L.pytorch.loggers.CSVLogger(
      save_dir=os.getcwd(),
      name='csv_logs')

  if (config.checkpointing.resume_from_ckpt
      and config.checkpointing.resume_ckpt_path is not None
      and utils.fsspec_exists(
        config.checkpointing.resume_ckpt_path)):
    ckpt_path = config.checkpointing.resume_ckpt_path
    logger.info(f'Resuming training at {ckpt_path}')
  else:
    ckpt_path = None

  callbacks = []
  if 'callbacks' in config:
    for _, callback in config.callbacks.items():
      callbacks.append(hydra.utils.instantiate(callback))
# change
  train_ds, valid_ds = dataloader.get_dataloaders(
    config, tokenizer)
  _print_batch(train_ds, valid_ds, tokenizer)

  if config.training.from_pretrained is not None and ckpt_path is None:
    logger.info(f'Loading pretrained model from {config.training.from_pretrained}')
    # load pretraining checkpoint
    if 'kuleshov-group/' in config.training.from_pretrained:
      # load from hf
      model = diffusion.Diffusion(config, tokenizer=tokenizer)
      state_dict = transformers.AutoModelForMaskedLM.from_pretrained(
          config.training.from_pretrained,
          trust_remote_code=True,
          local_files_only=True
      ).state_dict()
      model.load_state_dict(state_dict)
    else:
      model = diffusion.Diffusion.load_from_checkpoint(
        config.training.from_pretrained,
        tokenizer=tokenizer,
        config=config,
        strict=False)


    # add buffers for grid search
    model.register_buffer('sampling_eps_min', torch.tensor(
      config.training.sampling_eps_min))
    model.register_buffer('sampling_eps_max', torch.tensor(
      config.training.sampling_eps_max))
  else:
    logger.info(f'Initializing new model')
    model = diffusion.Diffusion(
      config, tokenizer=tokenizer)
    # model = diffusion.Diffusion(
    #   config, tokenizer=valid_ds.tokenizer)
  trainer = hydra.utils.instantiate(
    config.trainer,
    default_root_dir=os.getcwd(),
    callbacks=callbacks,
    strategy=hydra.utils.instantiate(config.strategy),
    logger=tb_logger)

  trainer.fit(model, train_ds, valid_ds, ckpt_path=ckpt_path)
  
@hydra.main(version_base=None, config_path='configs',
            config_name='config')
def main(config):
  """Main entry point for training."""
  L.seed_everything(config.seed)
  if config.mode != 'sample_eval':
    _print_config(config, resolve=True, save_cfg=True)
  
  logger = utils.get_logger(__name__)
  # change
  tokenizer = dataloader.get_tokenizer(config)

  if config.mode == 'sample_eval':
    config.wandb = None
    samples = generate_samples(config, logger, tokenizer)
  elif config.mode == 'ppl_eval':
    config.wandb = None
    _ppl_eval(config, logger, tokenizer)
  else:
    _train(config, logger, tokenizer)


if __name__ == '__main__':
  main()
