#!/usr/bin/env python3
import argparse, os, json
import torch, torchvision, torchvision.transforms as transforms
import numpy as np
from sklearn.metrics import accuracy_score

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

def mean_brightness(x):
    return x.mean(dim=(1,2,3)).cpu().numpy()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, default='artifacts/model.pth')
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([transforms.ToTensor()])
    testset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = load_model(args.model_path, device)
    all_labels=[]; all_preds=[]; brights=[]

    with torch.no_grad():
        for x,y in testloader:
            out = model(x.to(device))
            p = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(p.tolist()); all_labels.extend(y.numpy().tolist()); brights.extend(mean_brightness(x).tolist())

    all_labels=np.array(all_labels); all_preds=np.array(all_preds); brights=np.array(brights)
    tertiles = np.percentile(brights, [33,66])
    groups={'dark':[], 'medium':[], 'bright':[]}
    for i,b in enumerate(brights):
        if b<=tertiles[0]:
            groups['dark'].append(i)
        elif b<=tertiles[1]:
            groups['medium'].append(i)
        else:
            groups['bright'].append(i)

    results={}
    for name, idxs in groups.items():
        if len(idxs)==0:
            acc=None
        else:
            acc = float(accuracy_score(all_labels[idxs], all_preds[idxs]))
        results[name] = {'count': len(idxs), 'accuracy': acc}

    print('Per-group accuracy:', results)
    os.makedirs('artifacts', exist_ok=True)
    with open('artifacts/fairness.json','w') as f:
        json.dump(results, f, indent=2)
    print('Saved artifacts/fairness.json')
if __name__ == '__main__':
    main()
