import torch
import wandb
from lightning.pytorch.callbacks import Callback

#https://lightning.ai/docs/pytorch/stable/extensions/callbacks.html

class WandbPredictionLogger(Callback):
    def __init__(self, num_samples=8):
        super().__init__()
        self.num_samples = num_samples

    def _prepare_images(self, images, labels, preds):
        """Dénormalise et prépare les objets wandb.Image."""
        # Dénormalisation : x_orig = (x_norm * std) + mean
        # Formule : $x_{orig} = (x_{norm} \times 0.3081) + 0.1307$
        images_denorm = images * 0.3081 + 0.1307
        images_denorm = torch.clamp(images_denorm, 0, 1)

        images_list = []
        for img, gt, p in zip(images_denorm, labels, preds):
            img_np = (img.squeeze().cpu().numpy() * 255).astype("uint8")
            images_list.append(
                wandb.Image(img_np, caption=f"GT: {gt.item()}, Pred: {p.item()}")
            )
        return images_list

    def _upload_to_wandb(self, trainer, images_list, labels, preds):
        """Crée la table et l'envoie sur le dashboard."""
        table = wandb.Table(
            columns=["image", "ground_truth", "prediction"],
            data=[
                [img, gt.item(), p.item()] 
                for img, gt, p in zip(images_list, labels, preds)
            ]
        )
        trainer.logger.experiment.log({"val/predictions_table": table})

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        # On ne logue que pour le premier batch de validation
        if batch_idx == 0:
            x, y = batch
            
            images = x[:self.num_samples]
            labels = y[:self.num_samples]

            # Inférence
            pl_module.eval()
            with torch.no_grad():
                logits = pl_module(images.to(pl_module.device))
                preds = torch.argmax(logits, dim=1)
            pl_module.train()

            # Utilisation des sous-fonctions
            images_list = self._prepare_images(images, labels, preds)
            self._upload_to_wandb(trainer, images_list, labels, preds)