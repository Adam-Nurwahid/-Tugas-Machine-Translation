# predict.py
import torch
from tokenizers import Tokenizer
from transformer import Seq2SeqTransformer  # Sesuaikan dengan nama file model Anda


def translate(model, sentence, tokenizer, device, max_len=50):
    model.eval()

    # Normalisasi & Tokenisasi Input
    from util import normalize_string  # Gunakan normalizer yang sama
    src_normalized = normalize_string(sentence)
    src_ids = [tokenizer.token_to_id('<bos>')] + tokenizer.encode(src_normalized).ids + [tokenizer.token_to_id('<eos>')]
    src_tensor = torch.tensor(src_ids).unsqueeze(1).to(device)

    BOS_ID = tokenizer.token_to_id('<bos>')
    EOS_ID = tokenizer.token_to_id('<eos>')

    with torch.no_grad():
        memory = model.encode(src_tensor, None).to(device)
        ys = torch.ones(1, 1).fill_(BOS_ID).type(torch.long).to(device)

        for _ in range(max_len - 1):
            tgt_mask = (torch.triu(torch.ones(ys.size(0), ys.size(0))) == 1).transpose(0, 1)
            tgt_mask = tgt_mask.float().masked_fill(tgt_mask == 0, float('-inf')).masked_fill(tgt_mask == 1,
                                                                                              float(0.0)).to(device)

            out = model.decode(ys, memory, tgt_mask)
            out = out.transpose(0, 1)
            prob = model.generator(out[:, -1])
            _, next_word = torch.max(prob, dim=1)
            next_word_id = next_word.item()

            ys = torch.cat([ys, torch.ones(1, 1).type_as(src_tensor.data).fill_(next_word_id)], dim=0)
            if next_word_id == EOS_ID:
                break

    # Dekode output menjadi teks
    tgt_tokens = [tokenizer.id_to_token(i) for i in ys.squeeze().tolist()]
    return " ".join(tgt_tokens).replace(" <bos>", "").replace(" <eos>", "")


if __name__ == '__main__':
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Muat Tokenizer
    tokenizer = Tokenizer.from_file("bpe_tokenizer/tokenizer.json")

    # Konfigurasi dan Muat Model (harus sama persis dengan saat training)
    VOCAB_SIZE = tokenizer.get_vocab_size()
    EMB_SIZE = 512
    NHEAD = 8
    FFN_HID_DIM = 512
    NUM_ENCODER_LAYERS = 3
    NUM_DECODER_LAYERS = 3

    model = Seq2SeqTransformer(NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, EMB_SIZE,
                               NHEAD, VOCAB_SIZE, VOCAB_SIZE, FFN_HID_DIM, device=DEVICE).to(DEVICE)
    model.load_state_dict(torch.load('transformer_best.pt', map_location=DEVICE))

    # Coba terjemahkan beberapa kalimat
    sentences = [
        "i am a student.",
        "she likes to read books.",
        "this is a difficult sentence to translate correctly."
    ]

    for sentence in sentences:
        translation = translate(model, sentence, tokenizer, DEVICE)
        print(f"SRC: {sentence}")
        print(f"TRG: {translation}\n")