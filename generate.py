import torch
import pickle
from model import MiniGPT
import train

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. Kaydedilen Karakter Sözlüğünü Yükle
with open('vocab.pkl', 'rb') as f:
    vocab_data = pickle.load(f)

stoi = vocab_data['stoi']
itos = vocab_data['itos']
chars = vocab_data['chars']
vocab_size = len(chars)

encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: ''.join([itos[i] for i in l])

# 2. Model Mimarisini Kur ve Eğitilmiş Ağırlıkları Yükle
n_embd = train.n_embd
n_head = train.n_head
n_layer = train.n_layer
block_size = train.block_size

model = MiniGPT(vocab_size, n_embd, n_head, n_layer, block_size)

# DÜZELTİLEN SATIR: map_location parantez içine eklendi
model.load_state_dict(torch.load("mini_gpt.pt", map_location=device))
model.to(device)
model.eval()  # Modeli değerlendirme moduna alıyoruz (Dropout pasif)

# 3. Direkt Metin Üretim Fonksiyonu
# Temperature : Model ne kadar risk alacak, ne kadar yaratıcı olacak 
# temperature < 1 -> Model garantici davranır
# temperature > 1 -> Model risk alır, yaratıcı kelimeler üretebilir
# temperature > 2.5 -> Model saçmalayabilir, anlamlı kelimeler üretemeyebilir
def generate_text(prompt: str, max_new_tokens: int = 150, temperature: float = 0.8) -> str:
    """
    Verilen başlangıç metnini (prompt) kullanarak modelden otoregresif olarak yeni metin üretir.
    """
    # Başlangıç metnini token ID'lerine dönüştür; boşsa başlangıç token'ı [0] ata
    context_tokens = encode(prompt)
    if not context_tokens:
        context_tokens = [0]

    # Listeyi modelin beklediği (Batch_Size=1, Sequence_Length) boyutunda tensöre çevir
    idx = torch.tensor([context_tokens], dtype=torch.long, device=device)

    # Tahmin (inference) aşamasında bellek tasarrufu ve hız için gradyan hesaplamasını kapat
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Modelin maksimum bağlam penceresini (block_size) aşmamak için diziyi sondan kırp
            idx_cond = idx[:, -block_size:]

            # Modelden ham tahmin puanlarını (logits) al; eğitimdeki loss değerini yoksay (_)
            logits, _ = model(idx_cond)

            # Sadece son token'ın tahminlerini (:, -1, :) al ve rastgelelik ayarı için temperature'a böl
            logits = logits[:, -1, :] / temperature

            # Ham puanları sözlük boyutunda (dim=-1) olasılık dağılımına (%0-100) dönüştür
            probs = torch.softmax(logits, dim=-1)

            # Olasılık dağılımına göre ağırlıklı rastgele örnekleme ile 1 yeni token seç
            idx_next = torch.multinomial(probs, num_samples=1)

            # Seçilen yeni token'ı mevcut dizinin sonuna (zaman ekseninde, dim=1) ekle
            idx = torch.cat((idx, idx_next), dim=1)

    # Batch boyutunu kaldır (idx[0]), Python listesine çevir ve tekrar okunabilir metne dönüştür
    return decode(idx[0].tolist())

# 4. Direkt Çıktı Üretimi
prompt = "fatih"
temperature = 0.8
print(f"\n--- Prompt: '{prompt}' (Temperature: {temperature}) ---")
output = generate_text(prompt=prompt, max_new_tokens=150, temperature=temperature)
print(output)
