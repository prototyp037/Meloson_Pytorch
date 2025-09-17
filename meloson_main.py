import os
import platform
import random
import numpy as np
from typing import List, Dict, Any
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, IterableDataset
from transformers import (
    GPT2Config, 
    GPT2LMHeadModel, 
    AdamW, 
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import json

# Import your preprocessing functions
from meloson_preprocess import (
    notes_to_events, 
    sequence_to_midi, 
    create_event_vocabulary, 
    events_to_sequence, 
    has_excessive_rests
)

# Set random seeds for reproducibility
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# Platform-specific configuration
if os.name == "nt":  # Windows
    MIDI_DATASET_DIRECTORY = "C:\\Users\\037co\\Desktop\\MyStuff\\transformers\\datasets"
    batch_size = 1
elif platform.system() == "Darwin":  # macOS
    MIDI_DATASET_DIRECTORY = "/Users/gordonkim/Desktop/myStuff/ML_directory/transformers/"
    batch_size = 2
else:  # Linux
    MIDI_DATASET_DIRECTORY = "/home/gordon/Desktop/vastai/datasets/"
    batch_size = 4

# Configuration
CONFIG = {
    'seq_length': 1024,
    'step_size': 768,
    'vocab_size': None,  # Will be set after creating vocabulary
    'model_dim': 768,
    'num_layers': 24,
    'num_heads': 16,
    'learning_rate': 3e-5,
    'weight_decay': 1e-4,
    'batch_size': batch_size,
    'max_epochs': 999999,
    'save_every_n_epochs': 1,
    'model_save_path': 'meloson_gpt2_pytorch.pt',
    'log_every_n_steps': 100,
    'warmup_steps': 1000,
}

def get_midi_files(directory: str) -> List[str]:
    """Get all MIDI files from directory recursively."""
    filenames = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith((".mid", ".midi")):
                filenames.append(os.path.join(root, file))
    return filenames

class MIDIDataset(IterableDataset):
    """Iterable dataset for MIDI files with data augmentation."""
    
    def __init__(
        self, 
        filenames: List[str], 
        event_to_id: Dict[str, int], 
        seq_length: int = 1024,
        step_size: int = 768,
        augment_data: bool = True,
        rest_threshold: int = 20,
        random_start: bool = True,
        random_start_range: int = 1024
    ):
        self.filenames = filenames
        self.event_to_id = event_to_id
        self.seq_length = seq_length
        self.step_size = step_size
        self.augment_data = augment_data
        self.rest_threshold = rest_threshold
        self.random_start = random_start
        self.random_start_range = random_start_range
        
    def __iter__(self):
        """Generate training sequences from MIDI files."""
        # Shuffle filenames at the start of each epoch
        shuffled_filenames = self.filenames.copy()
        random.shuffle(shuffled_filenames)
        
        for filename in shuffled_filenames:
            try:
                # Apply data augmentation if enabled
                if self.augment_data:
                    pitch_shift = random.randint(-11, 11)
                    velocity_shift = random.randint(-7, 7)
                    time_scale = random.uniform(0.90, 1.12)
                else:
                    pitch_shift = 0
                    velocity_shift = 0
                    time_scale = 1.0
                
                # Process MIDI file
                events = notes_to_events(
                    filename, 
                    pitch_shift=pitch_shift,
                    velocity_shift=velocity_shift, 
                    time_scale=time_scale
                )
                sequence = events_to_sequence(events, self.event_to_id)
                sequence = np.array(sequence, dtype=np.int32)
                
                if len(sequence) <= self.seq_length:
                    continue  # Skip sequences that are too short
                
                # Determine starting index
                if self.random_start:
                    max_start = min(self.random_start_range, len(sequence) - self.seq_length - 1)
                    start_idx = 0 if max_start <= 0 else np.random.randint(0, max_start)
                else:
                    start_idx = 0
                
                # Generate sequences with sliding window
                num_sequences = (len(sequence) - self.seq_length - start_idx) // self.step_size
                
                for i in range(num_sequences):
                    input_seq = sequence[start_idx + i * self.step_size : start_idx + i * self.step_size + self.seq_length]
                    target_seq = sequence[start_idx + i * self.step_size + 1 : start_idx + i * self.step_size + self.seq_length + 1]
                    
                    # Skip sequences with excessive rests
                    if has_excessive_rests(input_seq.tolist(), threshold=self.rest_threshold):
                        continue
                    
                    yield {
                        'input_ids': torch.tensor(input_seq, dtype=torch.long),
                        'labels': torch.tensor(target_seq, dtype=torch.long)
                    }
                    
            except Exception as e:
                print(f"Error processing file {filename}: {e}")
                continue

class MelosonTrainer:
    """Custom trainer for MIDI generation model."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create vocabulary
        self.event_to_id, self.id_to_event = create_event_vocabulary()
        self.config['vocab_size'] = len(self.event_to_id)
        
        # Initialize model
        self.model = self._create_model()
        
        # Get data files
        self.train_files = get_midi_files(MIDI_DATASET_DIRECTORY)
        print(f"Found {len(self.train_files)} training files")
        
        # For validation, use a subset of training files (in practice you'd want separate val files)
        random.shuffle(self.train_files)
        val_split = max(1, len(self.train_files) // 20)  # 5% for validation
        self.val_files = self.train_files[:val_split]
        self.train_files = self.train_files[val_split:]
        
        print(f"Training files: {len(self.train_files)}")
        print(f"Validation files: {len(self.val_files)}")
        
    def _create_model(self) -> GPT2LMHeadModel:
        """Create GPT-2 model with custom vocabulary size."""
        config = GPT2Config(
            vocab_size=self.config['vocab_size'],
            n_positions=self.config['seq_length'],
            n_embd=self.config['model_dim'],
            n_layer=self.config['num_layers'],
            n_head=self.config['num_heads'],
            resid_pdrop=0.1,
            embd_pdrop=0.1,
            attn_pdrop=0.1,
            use_cache=False,  # Disable caching during training
        )
        
        model = GPT2LMHeadModel(config)
        model.to(self.device)
        
        # Enable mixed precision if available
        if torch.cuda.is_available():
            model = model.half()
        
        return model
    
    def _create_datasets(self):
        """Create training and validation datasets."""
        train_dataset = MIDIDataset(
            self.train_files,
            self.event_to_id,
            seq_length=self.config['seq_length'],
            step_size=self.config['step_size'],
            augment_data=True,
            rest_threshold=21
        )
        
        val_dataset = MIDIDataset(
            self.val_files,
            self.event_to_id,
            seq_length=self.config['seq_length'],
            step_size=self.config['step_size'],
            augment_data=False,  # No augmentation for validation
            rest_threshold=21
        )
        
        return train_dataset, val_dataset
    
    def train(self):
        """Main training loop."""
        # Create datasets
        train_dataset, val_dataset = self._create_datasets()
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.config['batch_size'],
            num_workers=0,  # Set to 0 for IterableDataset
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=self.config['batch_size'],
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        # Setup optimizer and scheduler
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-7
        )
        
        # Estimate steps per epoch (rough approximation)
        estimated_steps_per_epoch = len(self.train_files) * 10  # Rough estimate
        total_training_steps = estimated_steps_per_epoch * self.config['max_epochs']
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.config['warmup_steps'],
            num_training_steps=total_training_steps
        )
        
        # Mixed precision scaler
        scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None
        
        # Training loop
        global_step = 0
        
        for epoch in range(self.config['max_epochs']):
            print(f"\n=== Epoch {epoch + 1} ===")
            
            # Training phase
            self.model.train()
            total_loss = 0
            num_batches = 0
            
            pbar = tqdm(train_loader, desc=f"Training Epoch {epoch + 1}")
            
            for batch_idx, batch in enumerate(pbar):
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                if scaler:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(input_ids=input_ids, labels=labels)
                        loss = outputs.loss
                    
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    outputs = self.model(input_ids=input_ids, labels=labels)
                    loss = outputs.loss
                    loss.backward()
                    optimizer.step()
                
                scheduler.step()
                
                total_loss += loss.item()
                num_batches += 1
                global_step += 1
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{total_loss / num_batches:.4f}',
                    'lr': f'{scheduler.get_last_lr()[0]:.2e}'
                })
                
                # Log every N steps
                if global_step % self.config['log_every_n_steps'] == 0:
                    print(f"Step {global_step}: Loss = {loss.item():.4f}")
                
                # Break after reasonable number of batches per epoch (due to IterableDataset)
                if batch_idx >= estimated_steps_per_epoch // self.config['batch_size']:
                    break
            
            # Validation phase
            if len(self.val_files) > 0:
                self.model.eval()
                val_loss = 0
                val_batches = 0
                
                with torch.no_grad():
                    val_pbar = tqdm(val_loader, desc="Validation")
                    for batch_idx, batch in enumerate(val_pbar):
                        input_ids = batch['input_ids'].to(self.device)
                        labels = batch['labels'].to(self.device)
                        
                        if scaler:
                            with torch.cuda.amp.autocast():
                                outputs = self.model(input_ids=input_ids, labels=labels)
                                loss = outputs.loss
                        else:
                            outputs = self.model(input_ids=input_ids, labels=labels)
                            loss = outputs.loss
                        
                        val_loss += loss.item()
                        val_batches += 1
                        
                        val_pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})
                        
                        # Limit validation steps
                        if batch_idx >= 100:  # Only validate on 100 batches
                            break
                
                avg_val_loss = val_loss / val_batches if val_batches > 0 else 0
                print(f"Validation Loss: {avg_val_loss:.4f}")
            
            # Save model every N epochs
            if (epoch + 1) % self.config['save_every_n_epochs'] == 0:
                self.save_model(epoch + 1)
    
    def save_model(self, epoch: int):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'event_to_id': self.event_to_id,
            'id_to_event': self.id_to_event
        }
        
        save_path = f"meloson_gpt2_epoch_{epoch}.pt"
        torch.save(checkpoint, save_path)
        
        # Also save as the main model file
        torch.save(checkpoint, self.config['model_save_path'])
        print(f"Model saved to {save_path}")
    
    def load_model(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.event_to_id = checkpoint['event_to_id']
        self.id_to_event = checkpoint['id_to_event']
        print(f"Model loaded from {checkpoint_path}")
        return checkpoint['epoch']

def main():
    """Main training function."""
    print("Starting Meloson PyTorch Training")
    print("="*50)
    
    # Create trainer
    trainer = MelosonTrainer(CONFIG)
    
    # Load existing model if it exists
    if os.path.exists(CONFIG['model_save_path']):
        try:
            start_epoch = trainer.load_model(CONFIG['model_save_path'])
            print(f"Resuming training from epoch {start_epoch}")
        except Exception as e:
            print(f"Could not load existing model: {e}")
            print("Starting fresh training")
    
    # Start training
    trainer.train()

if __name__ == "__main__":
    main()