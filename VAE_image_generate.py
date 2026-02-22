import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_collect import PushingDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ImageVAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder (predicts posterior z from img_before)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),  # 64x64
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 16x16
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, stride=1, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, stride=1, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, stride=1, padding=1),  # 8x8
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(256 * 8 * 8, latent_dim)
        self.fc_logvar = nn.Linear(256 * 8 * 8, latent_dim)

        # Decoder (takes z + action -> img_after)
        # Input to decoder is latent_dim + 4 (action)
        self.decoder_input = nn.Linear(latent_dim + 4, 256 * 8 * 8)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 256, 3, stride=1, padding=1),  # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(256, 256, 3, stride=1, padding=1),  # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(256, 256, 3, stride=1, padding=1),  # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 64x64
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),  # 128x128
            nn.Sigmoid()  # Output pixels 0-1
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, img_before, action):
        # Encode
        x = self.encoder(img_before)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        # Sample z
        z = self.reparameterize(mu, logvar)

        # Condition on action
        action_onehot = F.one_hot(action.long(), num_classes=4).float().to(img_before.device)
        z_cond = torch.cat([z, action_onehot], dim=1)

        # Decode
        out = self.decoder_input(z_cond)
        out = out.view(out.size(0), 256, 8, 8)
        img_recon = self.decoder(out)

        return img_recon, mu, logvar


def train_imgpred_vae(dataset_train, dataset_test):
    print("\nTraining Image Prediction VAE...")

    dataloader_train = DataLoader(dataset_train, batch_size=8, shuffle=True)
    dataloader_test = DataLoader(dataset_test, batch_size=8, shuffle=False)

    model = ImageVAE(latent_dim=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    def loss_function(recon_x, x, mu, logvar):
        # MSE for reconstruction
        MSE = F.mse_loss(recon_x, x, reduction="sum")
        # KL Divergence
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return MSE + 0.1 * KLD  # Weight KLD slightly lower to prioritize crisp images

    train_losses = []
    test_losses = []
    epochs = 1000

    for epoch in range(epochs):
        # --- Training Phase ---
        model.train()
        total_train_loss = 0
        for batch in dataloader_train:
            img_b = batch['img_before'].to(device)
            action = batch['action'].to(device)
            img_a = batch['img_after'].to(device)  # Target is the NEXT image

            optimizer.zero_grad()
            recon, mu, logvar = model(img_b, action)
            loss = loss_function(recon, img_a, mu, logvar)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(dataloader_train)
        train_losses.append(avg_train_loss)

        # --- Testing Phase ---
        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for batch in dataloader_test:
                img_b = batch['img_before'].to(device)
                action = batch['action'].to(device)
                img_a = batch['img_after'].to(device)

                recon, mu, logvar = model(img_b, action)
                loss = loss_function(recon, img_a, mu, logvar)
                total_test_loss += loss.item()

        avg_test_loss = total_test_loss / len(dataloader_test)
        test_losses.append(avg_test_loss)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1:04d}: Train Loss: {avg_train_loss:.1f} | Test Loss: {avg_test_loss:.1f}")

    # Save Model
    torch.save(model.state_dict(), "imgpred_vae.pth")
    print("VAE Model saved.")

    # --- Plotting the Losses ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), np.log(train_losses), label='Train Loss', color='blue')
    plt.plot(range(1, epochs + 1), np.log(test_losses), label='Test Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Log Loss (MSE)')
    plt.title('VAE Train and Test Loss over Epochs')
    plt.legend()
    plt.grid(True)

    plot_filename = "vae_loss_plot.png"
    plt.savefig(plot_filename)
    plt.close()
    print(f"Training plot saved as {plot_filename}")

    return model

def test_imgpred_vae(dataset, model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # --- Visualization Block ---
    print("Generating visualization...")
    model.eval()

    # Get a single batch for visualization
    # We create a new iterator to just grab one batch
    vis_loader = DataLoader(dataset, batch_size=5, shuffle=True)
    batch = next(iter(vis_loader))

    img_b = batch['img_before'].to(device)
    action = batch['action'].to(device)
    img_a = batch['img_after'].to(device)

    with torch.no_grad():
        recon, _, _ = model(img_b, action)

    mseloss = F.mse_loss(recon, img_a, reduction="sum")
    print(f"test mse loss: {mseloss:.3f}")

    # Move to CPU for plotting
    img_b = img_b.cpu()
    img_a = img_a.cpu()
    recon = recon.cpu()

    # Create a figure with 5 rows (samples) and 3 columns (Before, Target, Pred)
    fig, axes = plt.subplots(5, 3, figsize=(10, 15))
    plt.subplots_adjust(wspace=0.1, hspace=0.2)

    action_names = ["Right", "Left", "Up", "Down"]  # Assuming 0-3 map to these roughly

    for i in range(5):
        # Current Image
        ax = axes[i, 0]
        ax.imshow(img_b[i].permute(1, 2, 0).numpy())
        ax.set_title(f"Start (Act: {batch['action'][i].item()})")
        ax.axis('off')

        # Target Next Image
        ax = axes[i, 1]
        ax.imshow(img_a[i].permute(1, 2, 0).numpy())
        ax.set_title("Target Next State")
        ax.axis('off')

        # Predicted Next Image
        ax = axes[i, 2]
        ax.imshow(recon[i].permute(1, 2, 0).numpy())
        ax.set_title("VAE Prediction")
        ax.axis('off')

    plt.suptitle("VAE Prediction Results: Current -> Target vs Predicted")
    plt.savefig("vae_results.png")
    plt.show()
    print("Visualization saved to 'vae_results.png'")
    # plt.show() # Uncomment if running locally with a display

def train():
    directory_tr = "DATA_SAMPLES"
    directory_te = "TEST_DATA_SAMPLES"
    # 2. Load Dataset
    print("Loading dataset into memory...")
    dataset_tr = PushingDataset(directory_tr)
    dataset_te = PushingDataset(directory_te)
    print(f"Loaded {len(dataset_tr) + len(dataset_te)} samples.")

    model = train_imgpred_vae(dataset_tr, dataset_te)

def test():
    directory_te = "TEST_DATA_SAMPLES"
    dataset_test = PushingDataset(directory_te)

    model = ImageVAE(latent_dim=64).to(device)
    model.load_state_dict(torch.load("imgpred_vae.pth", map_location=device))

    test_imgpred_vae(dataset_test, model)

if __name__ == "__main__":
    train()
    test()
