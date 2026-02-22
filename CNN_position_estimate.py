import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_collect import PushingDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PositionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: 3x128x128
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),  # 64x64
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # 32x32
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 16x16
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),  # 8x8
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),  # 8x8
            nn.ReLU()
        )
        self.flatten_dim = 128 * 8 * 8
        # Action is one-hot encoded (size 4)
        self.fc = nn.Sequential(
            nn.Linear(self.flatten_dim + 4, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 2)  # x, y prediction
        )

    def forward(self, img, action):
        features = self.conv(img)
        features = features.view(features.size(0), -1)

        # One-hot encode action and concatenate
        action_onehot = F.one_hot(action.long(), num_classes=4).float().to(img.device)

        combined = torch.cat([features, action_onehot], dim=1)
        return self.fc(combined)


def train_pospred_cnn(dataset_train, dataset_test):
    print("\nTraining Position Prediction CNN...")

    dataloader_train = DataLoader(dataset_train, batch_size=8, shuffle=True)
    dataloader_test = DataLoader(dataset_test, batch_size=8, shuffle=False)

    model = PositionCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.MSELoss()

    train_losses = []
    test_losses = []
    epochs = 100

    for epoch in range(epochs):
        # --- Training Phase ---
        model.train()
        total_train_loss = 0
        for batch in dataloader_train:
            img = batch['img_before'].to(device)
            action = batch['action'].to(device)
            target = batch['pos_after'].to(device)

            optimizer.zero_grad()
            pred = model(img, action)
            loss = criterion(pred, target)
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
                img = batch['img_before'].to(device)
                action = batch['action'].to(device)
                target = batch['pos_after'].to(device)

                pred = model(img, action)
                loss = criterion(pred, target)
                total_test_loss += loss.item()

        avg_test_loss = total_test_loss / len(dataloader_test)
        test_losses.append(avg_test_loss)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1:04d}: Train Loss: {avg_train_loss:.5f} | Test Loss: {avg_test_loss:.5f}")

    # Save Model
    torch.save(model.state_dict(), "pospred_cnn.pth")
    print("CNN Model saved.")

    # --- Plotting the Losses ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), np.log(train_losses), label='Train Loss', color='blue')
    plt.plot(range(1, epochs + 1), np.log(test_losses), label='Test Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Log MSE Loss')
    plt.title('CNN Train and Test Loss over Epochs')
    plt.legend()
    plt.grid(True)

    plot_filename = "cnn_loss_plot.png"
    plt.savefig(plot_filename)
    plt.close()
    print(f"Training plot saved as {plot_filename}")

def train():
    directory_tr = "DATA_SAMPLES"
    directory_te = "TEST_DATA_SAMPLES"
    # 2. Load Dataset
    print("Loading dataset into memory...")
    dataset_tr = PushingDataset(directory_tr)
    dataset_te = PushingDataset(directory_te)
    print(f"Loaded {len(dataset_tr) + len(dataset_te)} samples.")

    train_pospred_cnn(dataset_tr, dataset_te)

def test():
    directory_te = "TEST_DATA_SAMPLES"
    dataset_test = PushingDataset(directory_te)
    dataloader_test = DataLoader(dataset_test, batch_size=8, shuffle=False)

    model = PositionCNN().to(device)
    model.load_state_dict(torch.load("pospred_cnn.pth", map_location=device))
    total_test_loss = 0
    criterion = nn.MSELoss()
    with torch.no_grad():
        for batch in dataloader_test:
            img = batch['img_before'].to(device)
            action = batch['action'].to(device)
            target = batch['pos_after'].to(device)

            pred = model(img, action)
            loss = criterion(pred, target)
            total_test_loss += loss.item()

    avg_test_loss = total_test_loss / len(dataloader_test)
    print(f"avg test loss (MSE): {avg_test_loss:.5f}")


if __name__ == "__main__":
    train()
    test()