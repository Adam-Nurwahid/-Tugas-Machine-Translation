import unicodedata
import re
import numpy as np
import random
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
import torch
import torch
from sacrebleu.metrics import BLEU
from tokenizers import Tokenizer
from tqdm import tqdm
import matplotlib.pyplot as plt

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = range(4)
PAD_ID = 0
def collate_batch(batch):
    """
    batch: list of (src_ids[T1], trg_ids[T2]).
    Returns:
      src_pad: [Tsrc, B]
      trg_pad: [Ttrg, B]
      src_lens, trg_lens (optional if you need)
    """
    src_seqs, trg_seqs = zip(*batch)
    src_lens = [len(s) for s in src_seqs]
    trg_lens = [len(t) for t in trg_seqs]

    max_src = max(src_lens)
    max_trg = max(trg_lens)

    padded_src = torch.full((len(batch), max_src), PAD, dtype=torch.long)
    padded_trg = torch.full((len(batch), max_trg), PAD, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_seqs, trg_seqs)):
        padded_src[i, : len(s)] = s
        padded_trg[i, : len(t)] = t

    # transpose to [T, B] for your encoder/decoder
    return padded_src.t().contiguous(), padded_trg.t().contiguous()

def decode_ids(ids, itos, src=None, src_itos=None, return_tokens=False):
    tokens = []
    for i, tok_id in enumerate(ids):
        tok = tok_id.item()
        if tok == EOS:
            break
        if tok == PAD or tok == BOS:
            continue
        if tok == UNK and src is not None and src_itos is not None:
            if i < len(src):
                tokens.append(src_itos.get(src[i].item(), "<src-unk>"))
            else:
                tokens.append("<unk>")
        else:
            tokens.append(itos.get(tok, "<unk>"))
    return tokens if return_tokens else " ".join(tokens)


def create_mask(src, tgt, device):
    """
    Membuat semua mask yang dibutuhkan oleh Transformer.
    """
    src_seq_len = src.shape[0]
    tgt_seq_len = tgt.shape[0]

    # 1. Target mask (look-ahead mask)
    # Mencegah decoder melihat token di masa depan.
    tgt_mask = torch.triu(torch.ones((tgt_seq_len, tgt_seq_len), device=device) == 1, diagonal=1).transpose(0, 1)
    tgt_mask = tgt_mask.float().masked_fill(tgt_mask == 0, float('-inf')).masked_fill(tgt_mask == 1, float(0.0))

    # 2. Source & Target padding mask
    # Mencegah model memperhatikan token <pad>.
    src_padding_mask = (src == PAD_ID).transpose(0, 1).to(device)
    tgt_padding_mask = (tgt == PAD_ID).transpose(0, 1).to(device)

    return src_padding_mask, tgt_padding_mask, tgt_mask


def evaluate_bleu_sacrebleu(model, loader, tokenizer, device, max_len=50):
    model.eval()
    hypotheses = []
    references = []
    bleu = BLEU()
    BOS_ID = tokenizer.token_to_id('<bos>')
    EOS_ID = tokenizer.token_to_id('<eos>')
    PAD_ID = tokenizer.token_to_id('<pad>')

    with torch.no_grad():
        for src, trg in tqdm(loader, desc="Calculating BLEU"):
            src = src.to(device)
            B = src.shape[1] # Ukuran batch

            # Dapatkan kalimat referensi (target asli)
            for b in range(B):
                trg_b = trg[:, b]
                trg_ids = [t for t in trg_b.tolist() if t not in [BOS_ID, EOS_ID, PAD_ID]]
                references.append(tokenizer.decode(trg_ids))

            # Encode source sekali untuk seluruh batch
            memory = model.encode(src, None).to(device)

            # Decode kalimat satu per satu di dalam batch
            for b in range(B):
                memory_b = memory[:, b:b+1, :] # Ambil memory untuk satu kalimat
                ys = torch.ones(1, 1).fill_(BOS_ID).type(torch.long).to(device)

                for _ in range(max_len - 1):
                    tgt_mask = (torch.triu(torch.ones(ys.size(0), ys.size(0))) == 1).transpose(0, 1)
                    tgt_mask = tgt_mask.float().masked_fill(tgt_mask == 0, float('-inf')).masked_fill(tgt_mask == 1, float(0.0)).to(device)

                    out = model.decode(ys, memory_b, tgt_mask)
                    out = out.transpose(0, 1)
                    prob = model.generator(out[:, -1])
                    _, next_word = torch.max(prob, dim=1)
                    next_word_id = next_word.item()

                    ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word_id)], dim=0)
                    if next_word_id == EOS_ID:
                        break

                # Simpan hasil prediksi (hipotesis)
                hyp_ids = [t for t in ys[:, 0].tolist() if t not in [BOS_ID, EOS_ID, PAD_ID]]
                hypotheses.append(tokenizer.decode(hyp_ids))

    # Pastikan jumlah hipotesis dan referensi sama
    assert len(hypotheses) == len(references)

    score = bleu.corpus_score(hypotheses, [references])
    return score.score


def save_vocab(vocab, path):
    import json
    with open(path, "w") as f:
        json.dump(vocab, f)

def load_vocab(path):
    import json
    with open(path) as f:
        vocab = json.load(f)
    vocab = {k: int(v) for k, v in vocab.items()}
    itos = {v: k for k, v in vocab.items()}
    return vocab, itos

def load_pairs(path, max_pairs=None):
    """
    Memuat pasangan kalimat mentah dari file, melakukan normalisasi dasar.
    Fungsi ini TIDAK melakukan tokenisasi.
    """
    pairs = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_pairs and i >= max_pairs:
                break

            cols = line.rstrip("\n").split("\t")
            if len(cols) < 2:
                continue

            src, tgt = normalize_string(cols[0]), normalize_string(cols[1])

            if src and tgt: # Pastikan tidak ada kalimat kosong
                pairs.append((src, tgt))
    return pairs

def to_ascii(s: str) -> str:
    return (
        unicodedata.normalize("NFKD", s)
        .encode("ascii", "ignore")
        .decode("ascii")
    )


def normalize_and_tokenize(s: str):
	s = to_ascii(s).lower().strip()

	s = re.sub(r"\s+"," ",s)
	_token_re = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
	return _token_re.findall(s)

def normalize_string(s: str) -> str:
    s = to_ascii(s).lower().strip()
    s = re.sub(r"([.!?])", r" \1", s) # pisahkan tanda baca
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s) # hapus karakter non-alfabet
    s = re.sub(r"\s+", r" ", s).strip()
    return s

def to_ids(tokens, vocab, unk_log=None):
    ids = [BOS]
    for tok in tokens:
        tok_id = vocab.get(tok, UNK)
        if tok_id == UNK and unk_log is not None:
            unk_log.append(tok)
        ids.append(tok_id)
    ids.append(EOS)
    return ids

def pad_batch(batch, pad_id=PAD):
    max_len = max(len(x) for x in batch)
    return [seq + [pad_id] * (max_len - len(seq)) for seq in batch]

def split_pairs(pairs, train_ratio=0.8, val_ratio=0.1):
    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = pairs[:n_train]
    val = pairs[n_train : n_train + n_val]
    test = pairs[n_train + n_val :]
    return train, val, test

def plot_training_curves(history):
    """
    Membuat plot kurva training dan validation loss.
    """
    train_loss = history.get('train_loss', [])
    val_loss = history.get('val_loss', [])
    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_loss, 'b-o', label='Training Loss')
    plt.plot(epochs, val_loss, 'r-o', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Simpan plot sebagai file gambar
    plt.savefig('training_curves.png')
    print("Kurva pelatihan telah disimpan sebagai 'training_curves.png'")
    plt.close() # Menutup plot agar tidak ditampilkan di environment non-interaktif