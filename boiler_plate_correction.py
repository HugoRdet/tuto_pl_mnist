import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torchmetrics import Accuracy
from architecture.mlp import MNISTMLP # Import de ton modèle pur PyTorch

class LitMNIST(pl.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        # self.save_hyperparameters() permet de sauvegarder la config sur WandB/Checkpoints
        self.save_hyperparameters(config)
        
        # Choix de l'architecture basé sur le YAML
        hparams = config["hyperparameters"]
        
        if config["model_type"] == "mlp":
            self.model = MNISTMLP(
                input_size=hparams["input_size"],
                hidden_size=hparams["hidden_size"],
                num_classes=hparams["num_classes"]
            )
        else:
            raise ValueError(f"Architecture {config['model_type']} non supportée.")

        # Métriques
        self.train_acc = Accuracy(task="multiclass", num_classes=config["hyperparameters"]["num_classes"])
        self.val_acc = Accuracy(task="multiclass", num_classes=config["hyperparameters"]["num_classes"])
        self.loss=F.cross_entropy

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits =  self.forward(x)
        loss =self.loss(logits, y)
        
        
        acc = self.train_acc(logits, y)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        #batch unpacking
        x, y = batch
        #model forward
        logits = self.forward(x)
        #loss computation
        loss = self.loss(logits, y)
        
        #metrics
        acc = self.val_acc(logits, y)
        
        #logging
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.hyperparameters["learning_rate"])
    










import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torchmetrics import Accuracy
from architecture.mlp import MNISTMLP # Import de ton modèle pur PyTorch

class LitMNIST(pl.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        # self.save_hyperparameters() permet de sauvegarder la config sur WandB/Checkpoints
        self.save_hyperparameters(config)
        
        # Choix de l'architecture basé sur le YAML
        hparams = config["hyperparameters"]
        
        if config["model_type"] == "mlp":

            input_size=hparams["input_size"]
            hidden_size=hparams["hidden_size"]
            num_classes=hparams["num_classes"]

            self.model= None #just call the init of the model defined at ./architecture/mlp.py
        else:
            raise ValueError(f"Architecture {config['model_type']} non supportée.")

        # Métriques
        self.train_acc = Accuracy(task="multiclass", num_classes=config["hyperparameters"]["num_classes"])
        self.val_acc = Accuracy(task="multiclass", num_classes=config["hyperparameters"]["num_classes"])
        self.loss=F.cross_entropy

    def forward(self, x):
        #look at the file ./architecture/mlp.py
        pass

    def training_step(self, batch, batch_idx):
        #look below at the validation step
        pass

    def validation_step(self, batch, batch_idx):
        #batch unpacking
        x, y = batch
        
        #model forward
        logits = self.forward(x)
        
        #loss computation
        loss = self.loss(logits, y)
        
        #metrics
        acc = self.val_acc(logits, y)
        
        #logging
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/acc", acc, prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.hyperparameters["learning_rate"])