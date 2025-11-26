#!/usr/bin/env python3
import argparse, os, json
import torch, torch.nn as nn, torch.optim as optim
import torchvision, torchvision.transforms as transforms
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7,128), nn.ReLU(),
            nn.Linear(128,num_classes)
        )
    def forward(self,x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def save_image_grid(images, labels, preds, out_path, classes):
    npimgs = images.squeeze(1).permute(0,2,1).cpu().numpy()
    n = min(len(npimgs), 16)
    fig, axes = plt.subplots(4,4, figsize=(6,6))
    axes = axes.flatten()
    for i in range(n):
        axes[i].imshow(npimgs[i], cmap='gray')
        axes[i].set_title(f"GT:{classes[labels[i]]}\nP:{classes[preds[i]]}")
        axes[i].axis('off')
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.01)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    transform_train = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    transform_test = transforms.Compose([transforms.ToTensor()])

    trainset = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform_test)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    classes = trainset.classes
    model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for i, data in enumerate(trainloader):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
            if i % 100 == 99:
                print(f'Epoch {epoch+1}, batch {i+1}, loss {running/100:.4f}')
                running = 0.0

    # Evaluate
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    cm = confusion_matrix(all_labels, all_preds)
    acc = np.mean(np.array(all_preds)==np.array(all_labels)).item()

    os.makedirs('artifacts', exist_ok=True)
    torch.save(model.state_dict(), 'artifacts/model.pth')
    metrics = {'accuracy': float(acc)}
    with open('artifacts/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    plt.figure(figsize=(8,6))
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig('artifacts/confusion_matrix.png')
    plt.close()

    # sample predictions (first batch)
    dataiter = iter(testloader)
    images, labels = next(dataiter)
    preds_batch = model(images.to(device)).argmax(dim=1).cpu().numpy()
    save_image_grid(images, labels, preds_batch, 'artifacts/sample_predictions.png', classes)
    print('Saved artifacts to artifacts/')

if __name__ == '__main__':
    main()
