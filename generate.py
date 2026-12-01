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
def generate_text(prompt: str, max_new_tokens: int = 150, temperature: float = 0.8):
    context_tokens = encode(prompt)
    if not context_tokens:
        context_tokens = [0]

    idx = torch.tensor([context_tokens], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

    return decode(idx[0].tolist())

# 4. Direkt Çıktı Üretimi
prompt = "fatih"
temperature = 0.8
print(f"\n--- Prompt: '{prompt}' (Temperature: {temperature}) ---")
output = generate_text(prompt=prompt, max_new_tokens=150, temperature=temperature)
print(output)