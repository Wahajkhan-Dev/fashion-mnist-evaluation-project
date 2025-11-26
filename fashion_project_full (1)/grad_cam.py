#!/usr/bin/env python3
import argparse, os
import torch, torchvision, torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        self.model.zero_grad()
        outputs = self.model(input_tensor)
        if class_idx is None:
            class_idx = outputs.argmax(dim=1).item()
        score = outputs[0, class_idx]
        score.backward(retain_graph=True)
        weights = torch.mean(self.gradients, dim=(2,3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()

def load_sample():
    transform = transforms.Compose([transforms.ToTensor()])
    testset = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    img, label = testset[0]
    return img.unsqueeze(0), label

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, default='artifacts/model.pth')
    parser.add_argument('--output-dir', type=str, default='artifacts/gradcam')
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # create model matching train_and_evaluate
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
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    # target layer: second conv (index 3 in features = MaxPool2d after second conv), but hook on conv layer itself is index 2
    target_layer = model.features[2]
    camer = GradCAM(model, target_layer)
    input_tensor, label = load_sample()
    input_tensor = input_tensor.to(device)
    cam = camer(input_tensor)
    img_np = input_tensor[0].squeeze(0).cpu().numpy()

    fig, ax = plt.subplots(1,2, figsize=(8,4))
    ax[0].imshow(img_np, cmap='gray'); ax[0].set_title('Input'); ax[0].axis('off')
    ax[1].imshow(img_np, cmap='gray'); ax[1].imshow(cam, cmap='jet', alpha=0.5); ax[1].set_title('Grad-CAM'); ax[1].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'gradcam_sample.png'))
    plt.close()
    print('Saved Grad-CAM to', args.output_dir)
if __name__ == '__main__':
    main()
