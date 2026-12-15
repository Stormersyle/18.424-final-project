"""Run pinned Fairseq with optional recovery saves between validations."""

import os

from fairseq import checkpoint_utils
from fairseq_cli import train
from omegaconf import OmegaConf, open_dict


interval = int(os.environ.get("PIMENTEL_RECOVERY_INTERVAL", "0"))
original = train.validate_and_save


def validate_and_save(cfg, trainer, task, epoch_itr, valid_subsets, end_of_epoch):
    result = original(cfg, trainer, task, epoch_itr, valid_subsets, end_of_epoch)
    updates = trainer.get_num_updates()
    if interval and not end_of_epoch and not result[1] and updates and updates % interval == 0:
        with open_dict(cfg.checkpoint):
            recovery = OmegaConf.create(OmegaConf.to_container(cfg.checkpoint, resolve=True))
        recovery.save_interval_updates = interval
        recovery.keep_interval_updates = 2
        checkpoint_utils.save_checkpoint(recovery, trainer, epoch_itr, None)
    return result


train.validate_and_save = validate_and_save
train.cli_main()
