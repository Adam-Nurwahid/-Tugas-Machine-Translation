# train_tokenizer.py

from tokenizers import ByteLevelBPETokenizer
from pathlib import Path

# Path ke file data mentah Anda
data_file = "data/ind-eng/ind.txt"

# Path untuk menyimpan tokenizer yang sudah dilatih
tokenizer_path = Path("bpe_tokenizer")
tokenizer_path.mkdir(exist_ok=True)

# 1. Inisialisasi tokenizer
# Kita akan menggunakan Byte-Level BPE, yang sangat tangguh.
tokenizer = ByteLevelBPETokenizer()

# 2. Latih tokenizer
# Kita akan melatihnya pada semua kalimat (Inggris dan Indonesia)
# agar ia mempelajari vocabulary dari kedua bahasa.
tokenizer.train(
    files=[data_file],
    vocab_size=10000,  # Ukuran vocabulary, bisa diubah untuk ablation study
    min_frequency=2,
    special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
)

# 3. Simpan tokenizer
# Ini akan menghasilkan dua file: 'vocab.json' (mapping token ke id)
# dan 'merges.txt' (aturan BPE).
save_path = tokenizer_path / "tokenizer.json"
tokenizer.save(str(save_path))

print(f"Tokenizer BPE berhasil dilatih dan disimpan di: {save_path}")
print("Jalankan file main.py untuk memulai training model.")