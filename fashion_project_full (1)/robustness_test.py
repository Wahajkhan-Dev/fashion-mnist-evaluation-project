#!/usr/bin/env python3
import argparse, os, json
import torch, torchvision, torchvision.transforms as transforms
import numpy as np
from sklearn.metrics import accuracy_score
from scipy.ndimage import gaussian_filter

def add_gaussian_noise(x, std):
    noise = torch.randn_like(x) * std
    return torch.clamp(x + noise, 0.0, 1.0)

def add_blur_np(x_np, sigma):
    xb = np.empty_like(x_np)
    for i in range(x_np.shape[0]):
        xb[i,0] = gaussian_filter(x_np[i,0], sigma=sigma)
    return xb

def load_model(path, device):
    import torch.nn as nn
    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                          nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2))
            self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(64*7*7,128), nn.ReLU(), nn.Linear(128,10))
        def forward(self,x):
            x = self.features(x); x = self.classifier(x); return x
    model = SimpleCNN()
    model.load_state_dict(torch.load(path, map_location=device))
    model = model.to(device).eval()
    return model

def evaluate(model, loader, device):
    preds = []; labels = []
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            out = model(x); p = out.argmax(dim=1).cpu().numpy()
            preds.extend(p.tolist()); labels.extend(y.numpy().tolist())
    return accuracy_score(labels, preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, default='artifacts/model.pth')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--noise-std', type=float, default=0.1)
    parser.add_argument('--blur-radius', type=float, default=0.0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([transforms.ToTensor()])
    testset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = load_model(args.model_path, device)

    clean_acc = evaluate(model, testloader, device)
    print('Clean accuracy:', clean_acc)

    preds = []; labels = []
    with torch.no_grad():
        for x,y in testloader:
            x_n = add_gaussian_noise(x, args.noise_std).numpy()
            if args.blur_radius>0:
                x_n = add_blur_np(x_n, args.blur_radius)
            x_n = torch.tensor(x_n, dtype=x.dtype)
            out = model(x_n.to(device)); p = out.argmax(dim=1).cpu().numpy()
            preds.extend(p.tolist()); labels.extend(y.numpy().tolist())
    noisy_acc = accuracy_score(labels, preds)
    print(f'Noisy/Blur accuracy (std={args.noise_std}, blur={args.blur_radius}):', noisy_acc)

    os.makedirs('artifacts', exist_ok=True)
    results = {'clean_accuracy': float(clean_acc), 'noisy_accuracy': float(noisy_acc), 'noise_std': args.noise_std, 'blur_radius': args.blur_radius}
    with open('artifacts/robustness.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('Saved artifacts/robustness.json')
if __name__ == '__main__':
    main()
