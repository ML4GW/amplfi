import logging
import math
import sys
from pathlib import Path
from typing import Optional
import lightning.pytorch as pl
import torch
from ml4gw.transforms import ChannelWiseScaler
from amplfi.train.callbacks import SaveWandbUrl

Tensor = torch.Tensor
Distribution = torch.distributions.Distribution


class AmplfiModel(pl.LightningModule):
    """
    Amplfi model base class

    Encodes common functionality for all models,
    such as on-device augmentation and preprocessing,

    Args:
        checkpoint:
            Path to a model checkpoint to load. This will load in weights
            for both flow and embedding. Should only be specified when
            running `trainer.test`. For resuming a `trainer.fit` run from
            a checkpoint, use the --ckpt_path `Trainer` argument.
    """

    def __init__(
        self,
        inference_params: list[str],
        learning_rate: float,
        pct_start: float,
        train_outdir: Path,
        pretrained_path: str = None,
        strict_loading: bool = False,
        test_outdir: Optional[Path] = None,
        weight_decay: float = 0.0,
        verbose: bool = False,
    ):
        super().__init__()
        self._logger = self.init_logging(verbose)

        if test_outdir is None:
            test_outdir = train_outdir / "test_results"

        self.test_outdir = test_outdir
        self.train_outdir = train_outdir

        self.inference_params = inference_params

        self.save_hyperparameters()

        # initialize an unfit scaler here so that it is available
        # for the LightningModule to save and load from checkpoints
        self.scaler = ChannelWiseScaler(len(inference_params))

    def on_train_start(self):
        self.train_outdir.mkdir(exist_ok=True, parents=True)

    @property
    def _rank_zero_validation(self):
        return getattr(self.trainer.datamodule, "rank_zero_validation", False)

    def on_validation_start(self):
        if self._rank_zero_validation:
            self._validation_totals = {}
            self._validation_count = 0
            model = self.trainer.strategy.model
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                # No other rank enters the validation forward to sync buffers.
                self._sync_validation_forward = (
                    model.require_forward_param_sync
                )
                model.require_forward_param_sync = False

    def _accumulate_validation_metrics(self, batch_size, **metrics):
        self._validation_count += batch_size
        for name, metric in metrics.items():
            total = metric.detach().to(torch.get_default_dtype()) * batch_size
            if name in self._validation_totals:
                total += self._validation_totals[name]
            self._validation_totals[name] = total

    def on_validation_epoch_end(self):
        if not self._rank_zero_validation:
            return

        model = self.trainer.strategy.model
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model.require_forward_param_sync = self._sync_validation_forward

        metrics = {
            name: (total / self._validation_count).item()
            for name, total in self._validation_totals.items()
        }
        for name, mean in self.trainer.strategy.broadcast(metrics).items():
            self.log(
                name,
                mean,
                on_step=False,
                on_epoch=True,
                prog_bar=name == "valid_loss",
                sync_dist=False,
                batch_size=1,
            )

    def init_logging(self, verbose):
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        logging.basicConfig(
            format=log_format,
            level=logging.DEBUG if verbose else logging.INFO,
            stream=sys.stdout,
        )

        world_size, rank = self.get_world_size_and_rank()
        logger_name = self.__class__.__name__
        if world_size > 1:
            logger_name += f":{rank}"
        return logging.getLogger(logger_name)

    def get_world_size_and_rank(self) -> tuple[int, int]:
        """
        Name says it all, but generalizes to the case
        where we aren't running distributed training.
        """
        if not torch.distributed.is_initialized():
            return 1, 0
        else:
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()
            return world_size, rank

    def setup(self, stage):
        if self.hparams.pretrained_path and stage == "fit":
            self._logger.info(
                "Pretrained path provided as {}".format(
                    self.hparams.pretrained_path
                )
            )
            self._logger.info(
                "Attempting to restore model weights. "
                "Note that this overrides checkpoint provided "
                "using --ckpt_path to the Lightning CLI."
            )
            checkpoint = torch.load(
                self.hparams.pretrained_path, map_location=self.device
            )
            self.load_state_dict(
                checkpoint["state_dict"], strict=self.hparams.strict_loading
            )
            self._logger.info("Model weights restored from pretrained path.")
        self.scaler = self.trainer.datamodule.scaler

    def configure_optimizers(self):
        if not torch.distributed.is_initialized():
            world_size = 1
        else:
            world_size = torch.distributed.get_world_size()

        lr = self.hparams.learning_rate * math.sqrt(world_size)

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=self.hparams.weight_decay,
        )

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            pct_start=self.hparams.pct_start,
            total_steps=self.trainer.estimated_stepping_batches,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "valid_loss",
                "interval": "step",
            },
        }

    def scale(self, parameters, reverse: bool = False) -> Tensor:
        """
        Apply standard scaling to transformed parameters
        """
        parameters = parameters.transpose(1, 0)
        scaled = self.scaler(parameters, reverse=reverse)
        scaled = scaled.transpose(1, 0)
        return scaled

    def configure_callbacks(self):
        callbacks = [SaveWandbUrl()]
        return callbacks
