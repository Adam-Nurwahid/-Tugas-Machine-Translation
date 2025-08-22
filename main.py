# main.py (versi baru)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path
import random
from util import plot_training_curves
from tokenizers import Tokenizer

from util import load_pairs, split_pairs, create_mask, evaluate_bleu_sacrebleu  # Fungsi baru
from transformer import Seq2SeqTransformer  # Model baru

# --- Setup Awal & Dataset ---
PAD_ID = 0  # Pastikan ini ID dari tokenizer
BOS_ID = 1
EOS_ID = 2


class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer):
        self.tokenizer = tokenizer
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_tokens, trg_tokens = self.pairs[idx]

        # Enkode dengan <bos> dan <eos>
        src_ids = [BOS_ID] + self.tokenizer.encode(src_tokens).ids + [EOS_ID]
        trg_ids = [BOS_ID] + self.tokenizer.encode(trg_tokens).ids + [EOS_ID]

        return torch.tensor(src_ids), torch.tensor(trg_ids)


def collate_fn(batch):
    src_batch, tgt_batch = [], []
    for src_sample, tgt_sample in batch:
        src_batch.append(src_sample)
        tgt_batch.append(tgt_sample)

    src_padded = nn.utils.rnn.pad_sequence(src_batch, padding_value=PAD_ID)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, padding_value=PAD_ID)
    return src_padded, tgt_padded


# --- Fungsi Training & Evaluasi ---
def train_epoch(model, optimizer, loader, criterion, device):
    model.train()
    total_loss = 0
    for src, tgt in tqdm(loader):
        src, tgt = src.to(device), tgt.to(device)

        # Shift target untuk teacher forcing
        tgt_input = tgt[:-1, :]

        # Buat mask
        src_padding_mask, tgt_padding_mask, tgt_mask = create_mask(src, tgt_input, device)

        # Forward pass
        logits = model(src, tgt_input, src_padding_mask, tgt_padding_mask, tgt_mask)

        optimizer.zero_grad()

        # Hitung loss
        tgt_out = tgt[1:, :]
        loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for src, tgt in tqdm(loader):
            src, tgt = src.to(device), tgt.to(device)
            tgt_input = tgt[:-1, :]
            src_padding_mask, tgt_padding_mask, tgt_mask = create_mask(src, tgt_input, device)

            logits = model(src, tgt_input, src_padding_mask, tgt_padding_mask, tgt_mask)

            tgt_out = tgt[1:, :]
            loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))
            total_loss += loss.item()

    return total_loss / len(loader)


# --- Main Execution ---
if __name__ == "__main__":
    # Konfigurasi
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    EPOCHS = 10
    BATCH_SIZE = 32

    # 1. Muat Tokenizer
    tokenizer_path = "bpe_tokenizer/tokenizer.json"

    # TAMBAHKAN BARIS INI UNTUK DEBUGGING
    print(f"Mencari tokenizer di path absolut: {Path(tokenizer_path).resolve()}")

    if not Path(tokenizer_path).exists():
        print("Tokenizer belum dilatih! Jalankan train_tokenizer.py terlebih dahulu.")
        exit()
    tokenizer = Tokenizer.from_file(tokenizer_path)

    # 2. Muat dan Siapkan Data
    data_file = "data/ind-eng/ind.txt"
    pairs = load_pairs(data_file)  # Transformer bisa handle kalimat lebih panjang
    train_pairs, val_pairs, test_pairs = split_pairs(pairs, 0.8, 0.1)

    train_ds = TranslationDataset(train_pairs, tokenizer)
    val_ds = TranslationDataset(val_pairs, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, collate_fn=collate_fn)

    # 3. Inisialisasi Model Transformer
    VOCAB_SIZE = tokenizer.get_vocab_size()
    EMB_SIZE = 512
    NHEAD = 8
    FFN_HID_DIM = 512
    NUM_ENCODER_LAYERS = 3
    NUM_DECODER_LAYERS = 3

    model = Seq2SeqTransformer(NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, EMB_SIZE,
                               NHEAD, VOCAB_SIZE, VOCAB_SIZE, FFN_HID_DIM, device=DEVICE).to(DEVICE)

    # Inisialisasi bobot (praktik yang baik)
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)

    # 4. Loop Training
    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float('inf')
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, optimizer, train_loader, criterion, DEVICE)
        val_loss = evaluate(model, val_loader, criterion, DEVICE)

        # Simpan loss ke history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        
        print(f"Epoch: {epoch}, Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'transformer_best.pt')
            print("Model terbaik disimpan ke transformer_best.pt")

    # 5. Evaluasi Akhir dengan SacreBLEU
    print("\nMenghitung skor SacreBLEU pada data validasi...")
    model.load_state_dict(torch.load('transformer_best.pt'))
    bleu_score = evaluate_bleu_sacrebleu(model, val_loader, tokenizer, DEVICE)
    print(f"\nSacreBLEU Score: {bleu_score:.2f}")