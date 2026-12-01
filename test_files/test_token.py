# Normalde biz her harfi bir sayı olarak tanımlamıştık ancak yapay zeka sayıların büyüklüklerine göre harflerin
# hangisinin daha önemli olup olmadığı düşüncesine kapılmamalı. Biz de bundan dolayı her harfin bizim belirlediğimiz
# parametre sayılarına göre bir vektörle beraber tanımlayalım. Bu belirlediğimiz vektörler ilk başta rasgele sayılar
# olarak belirlenir, biz eğitim sürecinde bu sayıları (ağırlıkları) güncelleyeceğiz. İki farklı Embeddingimiz olacak:
# X = Token_Embedding(Harf) + Positional_Embedding(Konum) şeklinde formülümüz olacak

# Bu kod dosyasında ise biz bu üstteyi yapıyı test edeceğiz:

import numpy as np
import torch 
import torch.nn as nn

vocab_size = 17 # Tokenizer'dan çıkan benzersiz karakter sayısı
n_embd = 64 # Her karakterimize 64 parametreli bir vektör olarak tanımlayacağız
block_size = 8 # Modelin bir seferde bakacağı metin uzunluğu (Sequence Length)

'''
token_embedding_tensor = nn.embedding(vocab_size, n_embd)
position_embedding_tensor = nn.embedding(block_size, n_embd)

Üstteki gibi yazarsan bu hatayı alırsın

Traceback (most recent call last):
  File "/media/feren13/OrtakDepo/Folders/Projelerim/mini_gpt/test_token.py", line 17, in <module>
    token_embedding_tensor = nn.embedding(vocab_size, n_embd)
                             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
TypeError: embedding(): argument 'weight' (position 1) must be Tensor, not int

Çünkü embedding() fonksiyonu düşük seviyeli fonksiyonel bir işlemdir, paramtere olarak ağırlık yani bir tensor bekler.
Bu fonksiyon halihazırda ağırlıklar tanımlanmışken tablodan veri çekilirken kullanılır. 
'''
# Doğru kullanım nn.Embedding() fonksiyonudur, bu fonksiyon dirket otomatik olarak bir sinir ağını kurar.
token_embedding_tensor = nn.Embedding(vocab_size, n_embd)
position_embedding_tensor = nn.Embedding(block_size, n_embd)

# Örnek girdimiz
idx = torch.tensor([[7, 4, 8, 4, 0, 13, 10, 13]]) # Boyutu : (1, 8)
B, T = idx.shape

# Verileri Çekme
tok_emb = token_embedding_tensor(idx) # Boyutu: (1, 8, 64)
# pos_emb = position_embedding_tensor(idx) Bunu böyle yaparsak tok_emb'ten farkı kalmıyor bizim girdinin konumlarını çekmemiz gerekiyor

pos = torch.arange(T) # T idx tensorunun konum indexlerini çekti: [0, 1, 2, 3, 4, 5, 6, 7]
pos_emb = position_embedding_tensor(pos) # Boyutu : (8, 64)

# Üstteki yazılarımda gösterdiğim formülü uygulama
X = pos_emb + tok_emb # PyTorch burada pos_emb tensoruna hayali olarak bir boyut ekler ve otomatik olarak genişletir (Broadcasting)

print(f"İlk Girdimizin Şekli: {idx.shape}")
print(f"Nihai Sonucumuzun Şekli: {X.shape}")

