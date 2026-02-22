import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_collect import PushingDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PositionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_dim = 3 * 128 * 128 + 4
        self.fc1 = nn.Linear(self.input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 2)

    def forward(self, img, action):
        x = img.view(img.size(0), -1)
        action_onehot = F.one_hot(action.long(), num_classes=4).float().to(img.device)
        x = torch.cat([x, action_onehot], dim=1)

        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def train_pospred_mlp(dataset_train, dataset_test):
    print("\nTraining Position Prediction MLP...")

    dataloader_train = DataLoader(dataset_train, batch_size=8, shuffle=True)
    dataloader_test = DataLoader(dataset_test, batch_size=8, shuffle=False)

    model = PositionMLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.MSELoss()

    # Lists to store metrics for plotting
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
    torch.save(model.state_dict(), "pospred_mlp.pth")
    print("MLP Model saved.")

    # --- Plotting the Losses ---
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), np.log(train_losses), label='Train Loss', color='blue')
    plt.plot(range(1, epochs + 1), np.log(test_losses), label='Test Loss', color='orange')
    plt.xlabel('Epoch')
    plt.ylabel('Log MSE Loss')
    plt.title('Train and Test Loss over Epochs')
    plt.legend()
    plt.grid(True)

    plot_filename = "loss_plot_mlp.png"
    plt.savefig(plot_filename)
    print(f"Training plot saved as {plot_filename}")

def train():
    directory_tr = "DATA_SAMPLES"
    directory_te = "TEST_DATA_SAMPLES"
    # 2. Load Dataset
    print("Loading dataset into memory...")
    dataset_tr = PushingDataset(directory_tr)
    dataset_te = PushingDataset(directory_te)
    print(f"Loaded {len(dataset_tr) + len(dataset_te)} samples.")

    train_pospred_mlp(dataset_tr, dataset_te)

def test():
    directory_te = "TEST_DATA_SAMPLES"
    dataset_test = PushingDataset(directory_te)
    dataloader_test = DataLoader(dataset_test, batch_size=8, shuffle=False)

    model = PositionMLP().to(device)
    model.load_state_dict(torch.load("pospred_mlp.pth", map_location=device))
    total_test_loss = 0
    criterion = nn.MSELoss()
    with torch.no_grad():
        for batch in dataloader_test:
            img = batch['img_before'].to(device)
            action = batch['action'].to(device)
            target = batch['pos_after'].to(device)

            pred = model(img, action)

            print(f"pred: {pred}, target:{target}")
            loss = criterion(pred, target)
            total_test_loss += loss.item()

    avg_test_loss = total_test_loss / len(dataloader_test)
    print(f"avg test loss (MSE): {avg_test_loss:.5f}")


if __name__ == "__main__":
    train()
    test()
