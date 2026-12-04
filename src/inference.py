import os
import torch
from torchvision import transforms as T
from PIL import Image
import numpy as np
from model import Pix2PixGenerator_convnext_tiny, Pix2PixGenerator_convnext_base
import config
from dataset import HEIFPairedDataset
from tqdm import tqdm


def load_model(checkpoint_path, device, n_channels):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    gen_encoder = checkpoint['generator_encoder']
    if gen_encoder == 'convnext_tiny':
        model = Pix2PixGenerator_convnext_tiny(out_channels=n_channels)
    elif gen_encoder == 'convnext_base':
        model = Pix2PixGenerator_convnext_base(out_channels=n_channels)
    else:
        raise ValueError(f"Unknown GENERATOR_MODEL: {gen_encoder}. Supported: 'convnext_tiny', 'convnext_base'.")
    model.load_state_dict(checkpoint['generator_state_dict'])
    model.to(device)
    model.eval()
    return model


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model from {config.CHECKPOINT_PATH}")
    model = load_model(os.path.join(config.CHECKPOINT_PATH), device, config.N_CHANNELS)
    os.makedirs(config.INFER_OUTPUT_DIR, exist_ok=True)
    # Transform: only ToTensor and Normalize
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # Use the test split CSV
    test_dataset = HEIFPairedDataset(csv_file=config.TEST_CSV, augment=False)

    for i in tqdm(range(len(test_dataset)), desc="Inference"):
        he_img, _ = test_dataset[i]  # Only need H&E for inference
        he_path = test_dataset.data.iloc[i]['HE_path']
        fname = os.path.basename(he_path)
        he_tensor = he_img.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(he_tensor)
            pred = pred.squeeze(0).cpu().numpy()  # (3, H, W)
            pred = np.transpose(pred, (1, 2, 0))  # (H, W, 3)
            pred = (pred + 1) / 2  # Rescale from [-1, 1] to [0, 1]
            pred = np.clip(pred, 0, 1)
        out_path = os.path.join(config.INFER_OUTPUT_DIR, fname.replace('.tif', '_pred.npy'))
        np.save(out_path, pred)
        # print(f"Saved prediction: {out_path}")

if __name__ == "__main__":
    main()
