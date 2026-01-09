import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from collections import Counter
from tqdm import tqdm

# ---------- 1. Dataset ----------
class Seq2SeqDataset(Dataset):
    def __init__(self, src_texts, tgt_texts, src_vocab, tgt_vocab, src_max_len=200, tgt_max_len=12):
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.src_max_len = src_max_len
        self.tgt_max_len = tgt_max_len

    def __len__(self):
        return len(self.src_texts)

    def tokenize(self, text, vocab, max_len, is_target=False):
        tokens = text.split()
        if is_target:
            tokens = ["<sos>"] + tokens[:max_len-2] + ["<eos>"]
        else:
            tokens = tokens[:max_len]
        ids = [vocab.get(t, vocab["<unk>"]) for t in tokens]
        ids += [vocab["<pad>"]] * (max_len - len(ids))
        return ids

    def __getitem__(self, idx):
        src_ids = self.tokenize(self.src_texts[idx], self.src_vocab, self.src_max_len)
        tgt_ids = self.tokenize(self.tgt_texts[idx], self.tgt_vocab, self.tgt_max_len, is_target=True)
        return torch.tensor(src_ids), torch.tensor(tgt_ids)

# ---------- 2. Modèle BiLSTM avec Attention ----------
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.LSTM(emb_dim, enc_hid_dim, bidirectional=True)
        self.fc = nn.Linear(enc_hid_dim * 2, dec_hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src = [src_len, batch_size]
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.rnn(embedded)
        # outputs = [src_len, batch_size, hid_dim * 2]
        # hidden = [2, batch_size, hid_dim]
        # cell = [2, batch_size, hid_dim]

        hidden = torch.tanh(self.fc(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)))
        cell = torch.tanh(self.fc(torch.cat((cell[-2,:,:], cell[-1,:,:]), dim=1)))
        return outputs, hidden.unsqueeze(0), cell.unsqueeze(0)

class Attention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        self.attn = nn.Linear((enc_hid_dim * 2) + dec_hid_dim, dec_hid_dim)
        self.v = nn.Linear(dec_hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        # hidden = [1, batch, dec_hid]
        # encoder_outputs = [src_len, batch, enc_hid*2]
        batch_size = encoder_outputs.shape[1]
        src_len = encoder_outputs.shape[0]
        hidden = hidden.repeat(src_len, 1, 1)  # [src_len, batch, dec_hid]
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)  # [src_len, batch]
        return torch.softmax(attention, dim=0)

class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout, attention):
        super().__init__()
        self.output_dim = output_dim
        self.attention = attention
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.LSTM((enc_hid_dim * 2) + emb_dim, dec_hid_dim)
        self.fc_out = nn.Linear((enc_hid_dim * 2) + dec_hid_dim + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell, encoder_outputs):
        # input = [batch_size]
        # hidden = [1, batch, dec_hid]
        # cell = [1, batch, dec_hid]
        input = input.unsqueeze(0)  # [1, batch]
        embedded = self.dropout(self.embedding(input))  # [1, batch, emb]
        a = self.attention(hidden, encoder_outputs)  # [src_len, batch]
        a = a.unsqueeze(1)  # [src_len, 1, batch]
        encoder_outputs = encoder_outputs.permute(1, 0, 2)  # [batch, src_len, enc_hid*2]
        weighted = torch.bmm(a.permute(1, 0, 2), encoder_outputs)  # [batch, 1, enc_hid*2]
        weighted = weighted.permute(1, 0, 2)  # [1, batch, enc_hid*2]
        rnn_input = torch.cat((embedded, weighted), dim=2)
        output, (hidden, cell) = self.rnn(rnn_input, (hidden, cell))
        assert (output == hidden).all()
        embedded = embedded.squeeze(0)
        output = output.squeeze(0)
        weighted = weighted.squeeze(0)
        prediction = self.fc_out(torch.cat((output, weighted, embedded), dim=1))
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # src = [src_len, batch_size]
        # trg = [trg_len, batch_size]
        batch_size = trg.shape[1]
        trg_len = trg.shape[0]
        trg_vocab_size = self.decoder.output_dim
        outputs = torch.zeros(trg_len, batch_size, trg_vocab_size).to(self.device)
        encoder_outputs, hidden, cell = self.encoder(src)
        input = trg[0,:]  # <sos>
        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell, encoder_outputs)
            outputs[t] = output
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[t] if teacher_force else top1
        return outputs

# ---------- 3. Fonction d'entraînement ----------
def build_vocab(texts, min_freq=2):
    counter = Counter()
    for text in texts:
        counter.update(text.split())
    vocab = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>": 3}
    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab

def train_bilstm_baseline(texts, summaries, output_dir: str, epochs=20):  # 20 au lieu de 300 (plus réaliste)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Vocabulaires
    src_vocab = build_vocab(texts)
    tgt_vocab = build_vocab(summaries)
    
    # Dataset & DataLoader
    dataset = Seq2SeqDataset(texts, summaries, src_vocab, tgt_vocab)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
    
    # Modèle
    ENC_EMB_DIM = 128
    DEC_EMB_DIM = 128
    ENC_HID_DIM = 256
    DEC_HID_DIM = 512
    ENC_DROPOUT = 0.5
    DEC_DROPOUT = 0.5

    attn = Attention(ENC_HID_DIM, DEC_HID_DIM)
    enc = Encoder(len(src_vocab), ENC_EMB_DIM, ENC_HID_DIM, DEC_HID_DIM, ENC_DROPOUT)
    dec = Decoder(len(tgt_vocab), DEC_EMB_DIM, ENC_HID_DIM, DEC_HID_DIM, DEC_DROPOUT, attn)
    model = Seq2Seq(enc, dec, device).to(device)
    
    optimizer = optim.Adagrad(model.parameters(), lr=0.01)  # AdaGrad comme dans l'article
    criterion = nn.CrossEntropyLoss(ignore_index=src_vocab["<pad>"])

    model.train()
    for epoch in tqdm(range(epochs), desc="BiLSTM Training"):
        total_loss = 0
        for i, (src_batch, tgt_batch) in enumerate(dataloader):
            src = torch.stack(src_batch).transpose(0, 1).to(device)  # [src_len, batch]
            tgt = torch.stack(tgt_batch).transpose(0, 1).to(device)  # [tgt_len, batch]
            
            optimizer.zero_grad()
            output = model(src, tgt)
            # output = [tgt_len, batch, output_dim]
            output_dim = output.shape[-1]
            output = output[1:].view(-1, output_dim)
            tgt = tgt[1:].view(-1)
            loss = criterion(output, tgt)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(dataloader):.4f}")
    
    torch.save({
        "model_state_dict": model.state_dict(),
        "src_vocab": src_vocab,
        "tgt_vocab": tgt_vocab
    }, f"{output_dir}/bilstm_model.pt")
    
    return model, src_vocab, tgt_vocab