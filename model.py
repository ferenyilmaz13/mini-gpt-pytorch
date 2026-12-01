import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module): # Her bir tokenin kendinden öncekiyle olan bağlantısını ve bağlam bilgisini toplamasını sağlar.
    """Tekil Self-Attention Başlığı"""

    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False) # Ben neyim? -> Diğer tokenlar için hangi bilgileri veriyorum?
        self.query = nn.Linear(n_embd, head_size, bias=False) # Ben ne arıyorum? -> Örnek: Bir sesli harf kendinden önce sessiz bir harf arayabilir.
        self.value = nn.Linear(n_embd, head_size, bias=False) # Bana dikkat (attetion) verirsen vereceğim asıl bilgidir.

        # Geleceği maskelemek için alt üçgen matris tamponu, kopya çekmesin diye
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor: # nn.Module girdi verince, mevcut token hangi işlemlerden geçip nasıl bir çıktı sağlayacağını belirler.
        B, T, C = x.shape
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)

        # Dikkat skorlarını hesapla
        # Scaled Dot-Product Attention (Ölçeklendirilmiş İç Çarpım Dikkati) saf matematik olarak uygulanışı
        # B : Batch / T : Zaman (Karakter) Uzunluğu
        # Query ve Key'in son iki boyutu değiştirilmiş (Matris çarpımı için) hali matris çarpımı yapılır, Sonucunda (B, T, T) formatında bir etkileşim tablosu oluşur.
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)  # Burada sayıların çok uçmaması için dengeleme yapıyoruz.
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))  # (B, T, T) # Geleceği maskeler, model kopya çekmemesi için
        wei = F.softmax(wei, dim=-1)  # (B, T, T) # Softmax fonksiyonu ile sonuçları 0-1 arasına çeker

        v = self.value(x) # (B, T, head_size) # Girdi vektörlerini Value vektörlerine dönüştürür
        out = wei @ v     # (B, T, head_size) # Geçmişindeki tokenların value vektörlerinin ortalaması almak için kullanılıri, mevcut vektöre katılır bu değer
        return out

class MultiHeadAttention(nn.Module): # Bu class ile birlikte birden fazla Head classını aynı anda çalıştırıyoruz gibi düşünülebilir. 
    #Üstte yazdığımız Head başlığını tek başına kulllanırsak sadece tokenlar arasındaki bir bağlantı arasındaki ilişkiyi incelerler.
    def __init__(self, num_heads: int, head_size: int, n_embd: int, block_size: int, dropout: float = 0.2):
        super().__init__()
        # Birinci Aşama: num_head kadar Head sınıfını oluşturup tek bir ModuleList içerisinde toplamak
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(num_heads)])
        # 2. Tüm başlıkların çıktıları birleştirildikten sonra (num\_heads \* head\_size = n\_embd)
        # Bilgileri birbirine katmak için projeksiyon katmanı
        self.proj = nn.Linear(num_heads * head_size, n_embd)

        # 3. Aşırı Öğrenmeyi engellemek için Dropout
        # ! Dropout nedir ve nasıl çalışır? : Eğitim süresince nörönlar arası bağlar çok güçlü olabilir (Ezberleme)
        # Bu ezberlemeyi kırmak için verdiğimiz 0-1 arası değere göre %(değer x 100) kadar nöronların değerleri geçici olarak 0 yapılır, o değerler güncellenemez
        # Bu sayede nöronlar arası bağlar bu kadar güçlü olmasının önüne geçilmiş olur, ezberleme ihtimali zorlaşır.
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Her bir başlığı girdi tensörü üzerinde (x) çalıştırılır.
        # Her başlığın çıktısı: (B, T, head_size)
        # dim= -1 üzerinden birleştirince: (B, T, num_heads * head_size) yani (B, T, n_embd)
        out = torch.cat([h(x) for h in self.heads], dim=-1) # torch.cat matrisleri birbirine birleştirir, her head classına aynı girdi tensörünü (x) veriyoruz. dim=-1 ile de otomatik kanal boyutunu belirlemek için kullanıyoruz
        # Lineer projeksiyon ve dropout uygula 
        out = self.dropout(self.proj(out)) 
        return out
        
        # Lineer projeksiyon nedir ve nasıl çalışır?

        # y = x.W + b bu nöronumuzdaki W matrisimiz girdimizin (x) boyutunu, şeklini dönüştürür ve değiştirir.
        # Eğer girdimiz a boyutundan b boyutuna dönüştürmek istiyorsak W matrisin boyutu (a, b) olur.
        # Sonucunda elde ettiğimiz y matrisi, x matrisinin istediğimiz işlemlerin uygulandığı izdüşümünü (projeksiyonu) olur.

        # Eğer Lineer projeksiyon varsa Lineer olmayan projeksiyon da vardır. -> FeedForward sınıfı

class FeedForward(nn.Module): # Etrafındaki tokenlardan aldığı bilgileri kendi üstünde kullanmak için oluşturulan her token için özel olarak bulunan bir sinir ağı sınıfıdır.
    # Basit ama güçlü bir MLP (Çok katmanlı algılayıcı), her bir tokenin bağımsız olarak düşünmesini sağlar
    def __init__(self, n_embd: int, dropout: float = 0.2): # n_embd: Herbir token kaç parametre ile temsil ediliyor ; dropout : ezberlemeyi engellemek için nörönların ne kadarının kapatılacağıdır (Örnek : %20)
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), # Lineer Projeksiyon (4 katı genişleme)
            nn.GELU(), # 2 Lineer Olmayan Aktivasyon (GPT modellerinin standardı olan GELU veya ReLU)
            nn.Linear(4 * n_embd, n_embd), # Lineer Projeksiyon (eski boyutlarına döndürme)
            nn.Dropout(dropout) # Düzenlileştirme
        )

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        # x boyutu: (Batch, Sequence Length, n\_embd) -&gt; (B, T, C)
        return self.net(x)

class Block(nn.Module): 
    # Bu yazdığımız FeedForward ve Attention katmanlarını LayerNorm ve Residual Connection ile birlikte birleştirir modelin çökmemesi için.
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.2):
        super().__init__()
        head_size = n_embd // n_head

        # İletişim Katmanı (Multi-Head Attention)
        self.sa = MultiHeadAttention(n_head, head_size, n_embd, block_size, dropout)
        # Düşünme Katmanı (FeedForward)
        self.ffwd = FeedForward(n_embd, dropout)
        # Normalizasyon Katmanı
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        # Pre-LN Mimarisi
        # Girdi önce LayerNorm'dan geçer, Attention uygulanır ve orijinal x ile toplanır (Residual)
        x = x + self.sa(self.ln1(x))
        # Sonra tekrar LayerNorm'dan geçer, FeedForward uygulanır ve toplanır (Residual)
        x = x + self.ffwd(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    """Tüm parçaları (Embedding, Bloklar, Çıktı Katmanı) birleştiren ana GPT modeli"""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        block_size: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.block_size = block_size

        # 1. Embedding Katmanları
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # 2. n_layer adet Transformer Bloğunu Sırayla Diziyoruz
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )

        # 3. Son Layer Normalization (BURADAKİ DEĞİŞKEN ADINA DİKKAT)
        self.ln_f = nn.LayerNorm(n_embd)

        # 4. Dil Modeli Çıktı Katmanı (Vektörden kelime/harf tahminine geçiş)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        B, T = idx.shape

        # 1. Token ve Konum Vektörlerini Topla
        tok_emb = self.token_embedding_table(idx)       # (B, T, n_embd)
        pos = torch.arange(T, device=idx.device)        # (T)
        pos_emb = self.position_embedding_table(pos)    # (T, n_embd)
        x = tok_emb + pos_emb                           # (B, T, n_embd)

        # 2. Transformer Bloklarından Geçir
        x = self.blocks(x)                              # (B, T, n_embd)

        # 3. Son LayerNorm ve Çıktı Logit'leri
        x = self.ln_f(x)                                # (B, T, n_embd)
        logits = self.lm_head(x)                        # (B, T, vocab_size)

        # 4. Kayıp (Loss) Hesaplama
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Eğitilen model ile adım adım (harf harf) yeni metin üretimi"""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]                   # (B, C)
            probs = F.softmax(logits, dim=-1)           # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)     # (B, T+1)
        return idx
