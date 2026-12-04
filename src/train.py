import os
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from model import Pix2PixGenerator_convnext_tiny, Pix2PixGenerator_convnext_base, Pix2PixGenerator_convnext_large, UNetGenerator256, PatchGANDiscriminator128, PatchGANDiscriminator256
from dataset import HEIFPairedDataset
import config
from tqdm import tqdm

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Dataset and DataLoader
    train_dataset = HEIFPairedDataset(
        csv_file=config.TRAIN_CSV,
        macenko=config.MACENKO,
        augment=True
    )
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS)

    val_dataset = HEIFPairedDataset(
        csv_file=config.VAL_CSV,
        macenko=config.MACENKO,
        augment=False  # No augmentation for validation
    )
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS)

    # Models
    print(f"Loading generator model: {config.GENERATOR_MODEL}")
    if config.GENERATOR_MODEL == 'convnext_tiny':
        netG = Pix2PixGenerator_convnext_tiny(out_channels=config.N_CHANNELS).to(device)
    elif config.GENERATOR_MODEL == 'convnext_base':
        netG = Pix2PixGenerator_convnext_base(out_channels=config.N_CHANNELS).to(device)
    elif config.GENERATOR_MODEL == 'convnext_large':
        netG = Pix2PixGenerator_convnext_large(out_channels=config.N_CHANNELS).to(device)
    elif config.GENERATOR_MODEL == 'UNet_no_convnext':
        netG = UNetGenerator256(out_channels=config.N_CHANNELS).to(device)
    else:
        raise ValueError(f"Unknown GENERATOR_MODEL: {config.GENERATOR_MODEL}. Supported: 'convnext_tiny', 'convnext_base', 'UNet_base'.")
    if config.IMAGE_SIZE == 128:
        netD = PatchGANDiscriminator128(in_channels=3+config.N_CHANNELS).to(device) # 3 + config.N_CHANNELS: 3 for RGB + N_CHANNELS for predicted channels
    elif config.IMAGE_SIZE == 256:
        netD = PatchGANDiscriminator256(in_channels=3+config.N_CHANNELS).to(device)
    else:
        raise ValueError(f"Unknown IMAGE_SIZE: {config.IMAGE_SIZE}. Supported: 128, 256.")

    # Losses
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()
    lambda_L1 = 100

    # Optimizers
    optimizer_G = optim.Adam(netG.parameters(), lr=config.LEARNING_RATE, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(netD.parameters(), lr=config.LEARNING_RATE, betas=(0.5, 0.999))

    # Learning rate schedulers: constant for first half, then linear decay to 0
    def lr_lambda(epoch):
        if epoch < config.EPOCHS // 2:
            return 1.0
        else:
            return max(0.0, 1.0 - (epoch - config.EPOCHS // 2) / (config.EPOCHS - config.EPOCHS // 2))

    
    scheduler_G = optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=lr_lambda)
    scheduler_D = optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda=lr_lambda)

    best_l1 = float('inf')
    start_epoch = 0
    
    # Resume from checkpoint if specified
    if config.RESUME_CHECKPOINT is not None:
        if os.path.exists(config.RESUME_CHECKPOINT):
            print(f"Loading checkpoint from {config.RESUME_CHECKPOINT}...")
            checkpoint = torch.load(config.RESUME_CHECKPOINT, map_location=device)
            
            # Verify model architecture matches
            if checkpoint.get('generator_encoder') != config.GENERATOR_MODEL:
                print(f"WARNING: Checkpoint generator model ({checkpoint.get('generator_encoder')}) "
                      f"differs from config ({config.GENERATOR_MODEL})")
            
            # Load generator state with potential channel mismatch handling
            gen_state_dict = checkpoint['generator_state_dict']
            current_gen_state = netG.state_dict()
            
            # Track if channels match for later use
            channels_match = True
            
            # Check if final layer has channel mismatch
            if 'final.weight' in gen_state_dict and 'final.weight' in current_gen_state:
                old_out_channels = gen_state_dict['final.weight'].shape[0]
                new_out_channels = current_gen_state['final.weight'].shape[0]
                
                if old_out_channels != new_out_channels:
                    channels_match = False
                    print(f"Channel mismatch detected: checkpoint has {old_out_channels} output channels, "
                          f"current model has {new_out_channels} output channels")
                    
                    # Extract specific channel weights if CHANNELS_TO_PREDICT is specified
                    if len(config.CHANNELS_TO_PREDICT) > 0 and new_out_channels == len(config.CHANNELS_TO_PREDICT):
                        print(f"Extracting weights for channels {config.CHANNELS_TO_PREDICT} from checkpoint...")
                        
                        # Extract the specific channels from the final layer
                        old_final_weight = gen_state_dict['final.weight']  # [old_channels, 128, 3, 3]
                        old_final_bias = gen_state_dict['final.bias']      # [old_channels]
                        
                        # Select only the specified channels
                        channel_indices = config.CHANNELS_TO_PREDICT
                        new_final_weight = old_final_weight[channel_indices, :, :, :]  # [new_channels, 128, 3, 3]
                        new_final_bias = old_final_bias[channel_indices]                # [new_channels]
                        
                        # Update the state dict with extracted weights
                        gen_state_dict['final.weight'] = new_final_weight
                        gen_state_dict['final.bias'] = new_final_bias
                        
                        # Load all weights including the extracted final layer
                        netG.load_state_dict(gen_state_dict)
                        print(f"Loaded pretrained encoder/decoder and extracted final layer weights for channels {config.CHANNELS_TO_PREDICT}")
                    else:
                        print(f"Loading encoder/decoder weights, reinitializing final layer randomly...")
                        
                        # Remove final layer weights from checkpoint
                        gen_state_dict = {k: v for k, v in gen_state_dict.items() 
                                        if not k.startswith('final.')}
                        
                        # Load everything except final layer
                        netG.load_state_dict(gen_state_dict, strict=False)
                        print("Loaded pretrained encoder/decoder, final layer initialized randomly")
                else:
                    netG.load_state_dict(gen_state_dict)
            else:
                netG.load_state_dict(gen_state_dict)
            
            # For discriminator, also handle channel mismatch
            disc_state_dict = checkpoint['discriminator_state_dict']
            current_disc_state = netD.state_dict()
            
            # Check if discriminator has channel mismatch in first layer
            if 'model.0.0.weight' in disc_state_dict and 'model.0.0.weight' in current_disc_state:
                old_disc_in_channels = disc_state_dict['model.0.0.weight'].shape[1]
                new_disc_in_channels = current_disc_state['model.0.0.weight'].shape[1]
                
                if old_disc_in_channels != new_disc_in_channels and len(config.CHANNELS_TO_PREDICT) > 0:
                    print(f"Discriminator channel mismatch: checkpoint has {old_disc_in_channels} input channels, "
                          f"current model has {new_disc_in_channels} input channels")
                    print(f"Extracting discriminator weights for H&E (0-2) + IF channels {config.CHANNELS_TO_PREDICT}...")
                    
                    # Extract the first layer weights
                    old_first_weight = disc_state_dict['model.0.0.weight']  # [64, old_in_channels, 4, 4]
                    
                    # The discriminator concatenates H&E (3 channels) + IF (N_CHANNELS)
                    # We keep H&E channels (0-2) and extract specific IF channels
                    he_channels = [0, 1, 2]  # H&E channels are always first 3
                    if_channel_indices = [3 + ch for ch in config.CHANNELS_TO_PREDICT]  # IF channels start at index 3
                    
                    all_channel_indices = he_channels + if_channel_indices
                    new_first_weight = old_first_weight[:, all_channel_indices, :, :]  # [64, new_in_channels, 4, 4]
                    
                    # Update discriminator state dict with extracted weights
                    disc_state_dict['model.0.0.weight'] = new_first_weight
                    # Bias doesn't need modification (output channels are the same)
                    
                    try:
                        netD.load_state_dict(disc_state_dict)
                        print(f"Loaded pretrained discriminator with extracted channel weights")
                    except RuntimeError as e:
                        print(f"WARNING: Could not load discriminator even after channel extraction: {e}")
                        print("Initializing discriminator from scratch")
                else:
                    try:
                        netD.load_state_dict(disc_state_dict)
                    except RuntimeError as e:
                        print(f"WARNING: Could not load discriminator state: {e}")
                        print("Initializing discriminator from scratch")
            else:
                try:
                    netD.load_state_dict(disc_state_dict)
                except RuntimeError as e:
                    print(f"WARNING: Could not load discriminator state: {e}")
                    print("Initializing discriminator from scratch")
            
            # Load optimizer states only if channels match (otherwise optimizer states have wrong dimensions)
            if channels_match:
                try:
                    optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
                    optimizer_D.load_state_dict(checkpoint['optimizer_D_state_dict'])
                    print("Loaded optimizer states")
                except Exception as e:
                    print(f"WARNING: Could not load optimizer states: {e}")
                    print("Initializing optimizers from scratch")
                
                # Load scheduler states if available
                if 'scheduler_G_state_dict' in checkpoint and 'scheduler_D_state_dict' in checkpoint:
                    try:
                        scheduler_G.load_state_dict(checkpoint['scheduler_G_state_dict'])
                        scheduler_D.load_state_dict(checkpoint['scheduler_D_state_dict'])
                        print("Loaded scheduler states")
                    except Exception as e:
                        print(f"WARNING: Could not load scheduler states: {e}")
                        print("Schedulers will continue from default state")
            else:
                print("Skipping optimizer state loading due to architecture change (will initialize from scratch)")
            
            # Restore training state - reset to 0 if architecture changed
            if channels_match:
                start_epoch = checkpoint.get('epoch', 0)
                best_l1 = checkpoint.get('best_l1', float('inf'))
                print(f"Resumed from epoch {start_epoch}, best L1: {best_l1:.6f}")
            else:
                print("Starting from epoch 0 due to architecture change")
        else:
            print(f"WARNING: Checkpoint file {config.RESUME_CHECKPOINT} not found. Starting from scratch.")
    
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    for epoch in range(start_epoch, config.EPOCHS):
        netG.train()
        netD.train()
        running_g_loss = 0.0
        running_d_loss = 0.0
        running_l1_loss = 0.0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.EPOCHS}')
        for he_img, if_img in pbar:
            # he_img is normalized to ImageNet mean/std in the dataset (range is not [0,1] or [-1,1])
            he_img = he_img.to(device)
            # if_img is already scaled to [-1, 1] in the dataset (generator final layer uses tanh activation)
            if_img = if_img.to(device)

            # --- Train Discriminator ---
            optimizer_D.zero_grad()

            # Real pairs
            pred_real = netD(he_img, if_img)
            real_label = torch.ones_like(pred_real, device=device)
            loss_D_real = criterion_GAN(pred_real, real_label)

            # Fake pairs
            fake_img = netG(he_img).detach()
            pred_fake = netD(he_img, fake_img)
            fake_label = torch.zeros_like(pred_fake, device=device)
            loss_D_fake = criterion_GAN(pred_fake, fake_label)

            # Total D loss
            loss_D = 0.5 * (loss_D_real + loss_D_fake)
            loss_D.backward()
            optimizer_D.step()

            # --- Train Generator ---
            optimizer_G.zero_grad()

            fake_img = netG(he_img)
            pred_fake = netD(he_img, fake_img)
            valid_label = torch.ones_like(pred_fake, device=device)

            loss_G_GAN = criterion_GAN(pred_fake, valid_label)
            loss_G_L1 = criterion_L1(fake_img, if_img)
            loss_G = loss_G_GAN + lambda_L1 * loss_G_L1
            loss_G.backward()

            optimizer_G.step()

            running_g_loss += loss_G.item() * he_img.size(0)
            running_d_loss += loss_D.item() * he_img.size(0)
            running_l1_loss += loss_G_L1.item() * he_img.size(0)
            
            # Update progress bar with current batch losses
            pbar.set_postfix({'G': f'{loss_G.item():.4f}', 'D': f'{loss_D.item():.4f}', 'L1': f'{loss_G_L1.item():.4f}'})

        epoch_g_loss = running_g_loss / len(train_loader.dataset)
        epoch_d_loss = running_d_loss / len(train_loader.dataset)
        epoch_l1_loss = running_l1_loss / len(train_loader.dataset)
        current_lr = optimizer_G.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{config.EPOCHS} - G Loss: {epoch_g_loss:.6f} | D Loss: {epoch_d_loss:.6f} | L1 Loss: {epoch_l1_loss:.6f} | LR: {current_lr:.6e}")
        
        netG.eval()
        val_l1_loss = 0.0
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc='Validation')
            for he_img, if_img in val_pbar:
                he_img = he_img.to(device)
                if_img = if_img.to(device)
                fake_img = netG(he_img)
                loss_G_L1 = criterion_L1(fake_img, if_img)
                val_l1_loss += loss_G_L1.item() * he_img.size(0)
                val_pbar.set_postfix({'val_L1': f'{loss_G_L1.item():.4f}'})
        val_l1_loss /= len(val_loader.dataset)
        print(f"Validation L1 Loss: {val_l1_loss:.6f}")

        # Now check and save best model
        if val_l1_loss < best_l1:
            best_l1 = val_l1_loss
            checkpoint = {
                'generator_encoder': config.GENERATOR_MODEL,
                'generator_state_dict': netG.state_dict(),
                'discriminator_state_dict': netD.state_dict(),
                'optimizer_G_state_dict': optimizer_G.state_dict(),
                'optimizer_D_state_dict': optimizer_D.state_dict(),
                'scheduler_G_state_dict': scheduler_G.state_dict(),
                'scheduler_D_state_dict': scheduler_D.state_dict(),
                'epoch': epoch + 1,
                'best_l1': best_l1,
                'macenko': config.MACENKO,
            }
            torch.save(checkpoint, os.path.join(config.CHECKPOINT_DIR, 'best_pix2pix_checkpoint.pth'))
            print("Saved new best generator, discriminator, optimizers, and schedulers (validation L1 improved).")

        # Step learning rate schedulers
        scheduler_G.step()
        scheduler_D.step()

if __name__ == "__main__":
    train()
