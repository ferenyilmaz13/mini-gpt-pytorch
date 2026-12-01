# 🚀 Mini-GPT: PyTorch ile Sıfırdan Transformer / GPT Mimarisi

Bu proje, Transformer Decoder (GPT) mimarisinin **PyTorch** kullanılarak herhangi bir hazır yüksek seviyeli model kütüphanesi (Hugging Face vb.) olmadan, **sıfırdan adım adım** kodlanmış hafif ve eğitilebilir bir uygulamasıdır. 

Proje, karakter tabanlı (character-level) bir otoregresif dil modeli olarak çalışmakta; verilen girdi metinleri (prompt) üzerinden olasılıksal metin üretimi gerçekleştirmektedir.

---

## 🛠️ Mimari ve Teknik Özellikler

- **Causal Self-Attention:** Gelecekteki karakterlerin görülmesini engelleyen alt üçgen maskeleme (*causal mask*) mekanizması.
- **Multi-Head Attention:** Metindeki farklı bağlamsal ilişkileri eşzamanlı öğrenebilen çok başlıklı dikkat yapısı.
- **Positional & Token Embeddings:** Karakter dizilimindeki hem anlamsal hem de konumsal bilgiyi vektör uzayına aktarma.
- **Transformer Block:** Artık bağlantılar (*Residual Connections*), *Layer Normalization* ve *Feed-Forward Neural Networks (FFN)* ile desteklenmiş blok yapısı.
- **Dinamik Konfigürasyon Yönetimi:** Model eğitimi sırasında kullanılan hiperparametrelerin (`n_embd`, `n_head`, `n_layer`, `block_size`) sözlük (`vocab.pkl`) dosyasıyla otomatik senkronizasyonu.
- **Temperature Scaling Inference:** Üretim sırasında metin çeşitliliğini/kararlılığını kontrol eden sıcaklık parametreli otoregresif çıkarım (`generate.py`).

---

## 📁 Proje Yapısı

```text
mini_gpt/
├── model.py      # Self-Attention, Multi-Head Attention, Block ve MiniGPT sınıfları
├── train.py      # Veri işleme, model eğitimi ve ağırlık kaydetme döngüsü
├── generate.py   # Eğitilmiş modeli yükleyip anında metin üreten çıkarım kodu
├── input.txt     # Eğitimde kullanılan metin veri seti (örn: TinyShakespeare)
├── .gitignore    # Sanal ortam ve eğitilmiş model ağırlıklarını hariç tutan yapı
└── README.md     # Proje dokümantasyonu
