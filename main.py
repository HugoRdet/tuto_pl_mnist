import lightning as L
from lightning.pytorch.loggers import WandbLogger
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import yaml # Pour lire ta config

from lightning.pytorch.profilers import PyTorchProfiler
# 1. On importe le WRAPPER Lightning, pas juste l'architecture
from lit_module import LitMNIST 
from callbacks.viz_callback import WandbPredictionLogger

def train():
    # Charger la config YAML
    with open("./config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Setup WandB
    wandb_logger = WandbLogger(project="tuto_lightning_mnist")

    transform = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    full_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    
    # Split 55k train / 5k val
    train_set, val_set = random_split(full_dataset, [55000, 5000])
    
    #dataset stuff
    train_loader = DataLoader(train_set, batch_size=64, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=64, num_workers=2)

    #boilerplate
    model = LitMNIST(config)


    profiler = PyTorchProfiler(
        dirpath="./profiler_logs",
        export_to_chrome=True, 
        schedule=None,         
    )

    viz_callback = WandbPredictionLogger(num_samples=10)
    
    # Trainer
    trainer = L.Trainer(
        max_epochs=5,
        logger=wandb_logger,
        accelerator="auto", 
        callbacks=[viz_callback],
        devices=1,
        profiler=None
    )

    # On passe les deux loaders pour avoir les courbes de validation
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

if __name__ == "__main__":
    train()