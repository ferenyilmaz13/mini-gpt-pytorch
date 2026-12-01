import torch
import pickle
from model import MiniGPT

# -----------------------------------------------------------------------------
# 1. Hiperparametreler (Model ve Eğitim Ayarları)
# -----------------------------------------------------------------------------
batch_size = 64         # Paralel işlenecek cümle/dizi sayısı
block_size = 8          # Modelin bir seferde geriye bakacağı maksimum karakter sayısı (Context Length)
max_iters = 5000        # Toplam eğitim adım (iterasyon) sayısı Kaç defa tekrar yapacağıdır
eval_interval = 200     # Kaç adımda bir kayıp (loss) değerini yazdıracağımız
learning_rate = 1e-3    # Öğrenme oranı (Learning Rate)
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # GPU varsa CUDA, yoksa CPU

# Model Mimari Parametreleri
n_embd = 128             # Embedding boyutu (Her bir tokenin kaç farklı özelliği olacak)
n_head = 4              # Multi-Head Attention başlık sayısı (her başlık 64 // 4 = 16 boyutunda) (Head Sayısı)
n_layer = 4             # Üst üste koyacağımız Transformer Bloğu sayısı (Block sayısı)
dropout = 0.2           # Dropout oranı

torch.manual_seed(61) # Sonuçların tekrarlanabilir olması için rastgelelik tohumu

# -----------------------------------------------------------------------------
# 2. Veri Seti Yükleme ve Hazırlık
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    # Tüm metni PyTorch Tensörüne çeviriyoruz   
    with open('input.txt', 'r', encoding='utf-8') as f: 
        text = f.read()

    text = text.lower()

    # Karakter sözlüğünü oluşturma (Vocabulary)
    chars = sorted(list(set(text)))
    vocab_size = len(chars)

    # Karakter <-> Sayı dönüşüm haritaları (Tokenizer)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]          # Metni sayılara çevirir
    decode = lambda l: ''.join([itos[i] for i in l])  # Sayıları metne çevirir


    data = torch.tensor(encode(text), dtype=torch.long)

    # Veriyi Eğitim (%90) ve Doğrulama (%10) olarak bölüyoruz
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    # Batch Veri Çekme Fonksiyonu
    def get_batch(split):
        data_src = train_data if split == 'train' else val_data
        # Rastgele başlangıç indeksleri seç
        ix = torch.randint(len(data_src) - block_size, (batch_size,))
        x = torch.stack([data_src[i : i + block_size] for i in ix])
        y = torch.stack([data_src[i + 1 : i + block_size + 1] for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y

# -----------------------------------------------------------------------------
# 3. Model, Optimizör ve Eğitim Döngüsü
# -----------------------------------------------------------------------------
    # Modeli başlatıyoruz ve ilgili cihaza (CPU/GPU) yüklüyoruz
    model = MiniGPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout)
    m = model.to(device)

    # Optimizör olarak AdamW kullanıyoruz
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    print(f"Model toplam parametre sayısı: {sum(p.numel() for p in m.parameters()) / 1e3:.2f}K")
    print("Eğitim Başlıyor...\n")

    for iter in range(max_iters):
        # Her eval_interval adımda bir kaybı ekrana yazdır
        if iter % eval_interval == 0 or iter == max_iters - 1:
            xb, yb = get_batch('train')
            logits, loss = model(xb, yb)
            print(f"Adım {iter:4d} | Eğitim Kaybı (Loss): {loss.item():.4f}")

        # 1. Batch çek
        xb, yb = get_batch('train')

        # 2. İleri besleme (Forward Pass) ve Kayıp Hesaplama
        logits, loss = model(xb, yb)

        # 3. Gradyanları sıfırla, geriye yayılım yap (Backward Pass) ve ağırlıkları güncelle
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

# -----------------------------------------------------------------------------
# 4. Eğitilen Model ile Metin Üretimi (Inference)
# -----------------------------------------------------------------------------
    print("\n--- Modelin Ürettiği Metin ---")
    context = torch.zeros((1, 1), dtype=torch.long, device=device)  # Başlangıç token'ı (0)
    generated_tokens = m.generate(context, max_new_tokens=100)[0].tolist()
    print(decode(generated_tokens))

    torch.save(model.state_dict(), 'mini_gpt.pt')

    with open('vocab.pkl', 'wb') as f:
        pickle.dump({'stoi' : stoi, "itos" : itos, "chars" : chars}, f)

    print("\n Model ağırlıkları ('mini_gpt.pt') ve sözlük ('vocab.pkl) başarıyla kaydedildi.")