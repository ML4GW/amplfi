import io
import os
import shutil

import h5py
import lightning.pytorch as pl
import s3fs
from lightning.fabric.utilities.apply_func import move_data_to_device
from lightning.pytorch.cli import SaveConfigCallback
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import grad_norm


class SaveConfigCallback(SaveConfigCallback):
    """
    Override of `lightning.pytorch.cli.SaveConfigCallback` for use with WandB
    to ensure all the hyperparameters are logged to the WandB dashboard.
    """

    def save_config(self, trainer, _, stage):
        if stage == "fit":
            if isinstance(trainer.logger, WandbLogger):
                # pop off unecessary trainer args
                config = self.config.as_dict()
                config.pop("trainer")
                trainer.logger.experiment.config.update(self.config.as_dict())

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        """
        Embed the full training config in every checkpoint.

        This enables checkpoints to be loaded without a separate
        config file.
        """
        if trainer.is_global_zero:
            import amplfi

            checkpoint["amplfi_config"] = self.parser.dump(
                self.config, skip_none=False
            )
            checkpoint["amplfi_version"] = amplfi.__version__


class SaveAugmentedBatch(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            datamodule = trainer.datamodule
            device = pl_module.device

            # build and save an example training batch
            # and parameters to disk
            batch = move_data_to_device(
                next(iter(trainer.train_dataloader)), device
            )
            strain, asds, parameters, snrs = datamodule.inject(
                *datamodule.prepare_training_batch(batch)
            )

            # save an example validation batch
            # and parameters to disk
            [val_cross, val_plus, val_parameters], [background] = next(
                iter(datamodule.val_dataloader())
            )
            val_cross, val_plus, val_parameters = (
                val_cross.to(device),
                val_plus.to(device),
                val_parameters.to(device),
            )
            background = background.to(device)
            keys = [
                k
                for k in datamodule.hparams.inference_params
                if k not in ["dec", "psi", "phi"]
            ]
            val_parameters = {
                k: val_parameters[:, i] for i, k in enumerate(keys)
            }
            val_strain, val_asds, val_parameters, val_snrs = datamodule.inject(
                background, val_cross, val_plus, val_parameters
            )

            save_dir = trainer.logger.log_dir or trainer.logger.save_dir

            if save_dir.startswith("s3://"):
                s3 = s3fs.S3FileSystem()
                with s3.open(f"{save_dir}/batch.h5", "wb") as s3_file:
                    with io.BytesIO() as f:
                        with h5py.File(f, "w") as h5file:
                            h5file["strain"] = strain.cpu().numpy()
                            h5file["asds"] = asds.cpu().numpy()
                            h5file["parameters"] = parameters.cpu().numpy()
                            h5file["snrs"] = snrs.cpu().numpy()
                        s3_file.write(f.getvalue())

                with s3.open(f"{save_dir}/val-batch.h5", "wb") as s3_file:
                    with io.BytesIO() as f:
                        with h5py.File(f, "w") as h5file:
                            h5file["strain"] = val_strain.cpu().numpy()
                            h5file["asds"] = val_asds.cpu().numpy()
                            h5file["parameters"] = val_parameters.cpu().numpy()
                            h5file["snrs"] = val_snrs.cpu().numpy()
                        s3_file.write(f.getvalue())
            else:
                with h5py.File(
                    os.path.join(save_dir, "train-batch.h5"), "w"
                ) as f:
                    f["strain"] = strain.cpu().numpy()
                    f["asds"] = asds.cpu().numpy()
                    f["parameters"] = parameters.cpu().numpy()
                    f["snrs"] = snrs.cpu().numpy()

                with h5py.File(
                    os.path.join(save_dir, "val-batch.h5"), "w"
                ) as f:
                    f["strain"] = val_strain.cpu().numpy()
                    f["asds"] = val_asds.cpu().numpy()
                    f["parameters"] = val_parameters.cpu().numpy()
                    f["snrs"] = val_snrs.cpu().numpy()


class SaveAugmentedSimilarityBatch(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            datamodule = trainer.datamodule
            device = pl_module.device
            # build and save an example training batch
            # and parameters to disk
            batch = move_data_to_device(
                next(iter(trainer.train_dataloader)), device
            )
            [ref, aug], asds, parameters = datamodule.inject(
                *datamodule.prepare_training_batch(batch)
            )

            save_dir = trainer.logger.log_dir or trainer.logger.save_dir

            with h5py.File(os.path.join(save_dir, "train-batch.h5"), "w") as f:
                f["ref"] = ref.cpu().numpy()
                f["aug"] = aug.cpu().numpy()
                f["asds"] = asds.cpu().numpy()
                f["parameters"] = parameters.cpu().numpy()

            # save an example validation batch
            # and parameters to disk
            [cross, plus, parameters], [background] = next(
                iter(datamodule.val_dataloader())
            )
            cross, plus, parameters = (
                cross.to(device),
                plus.to(device),
                parameters.to(device),
            )
            background = background.to(device)
            keys = [
                k
                for k in datamodule.hparams.inference_params
                if k not in ["dec", "psi", "phi"]
            ]
            parameters = {k: parameters[:, i] for i, k in enumerate(keys)}
            [ref, aug], asds, parameters = datamodule.inject(
                background, cross, plus, parameters
            )
            with h5py.File(os.path.join(save_dir, "val-batch.h5"), "w") as f:
                f["ref"] = ref.cpu().numpy()
                f["aug"] = aug.cpu().numpy()
                f["asds"] = asds.cpu().numpy()
                f["parameters"] = parameters.cpu().numpy()


class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    def on_train_end(self, trainer, pl_module):
        save_dir = trainer.logger.save_dir
        shutil.copy(self.best_model_path, os.path.join(save_dir, "best.ckpt"))


class GradientTracker(pl.Callback):
    def __init__(self, norm_type: int = 2):
        self.norm_type = norm_type

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        norms = grad_norm(pl_module, norm_type=self.norm_type)
        total_norm = norms[f"grad_{float(self.norm_type)}_norm_total"]
        self.log(f"grad_norm_{self.norm_type}", total_norm)


class SaveWandbUrl(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        if trainer.global_rank == 0 and trainer.logger is not None:
            pl_module._logger.info("Saving Wandb Url")
            save_dir = trainer.logger.save_dir
            maybe_wandb_logger = trainer.loggers[-1]
            if isinstance(maybe_wandb_logger, pl.loggers.WandbLogger):
                url = maybe_wandb_logger.experiment.url
                s3 = s3fs.S3FileSystem()
                if save_dir.startswith("s3://"):
                    with s3.open(f"{save_dir}/wandb_url.txt", "wb") as s3_file:
                        s3_file.write(url.encode())
                else:
                    with open(
                        os.path.join(save_dir, "wandb_url.txt"), "w"
                    ) as f:
                        f.write(url)
