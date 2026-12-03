# Bu kod dosyasının amacı bundan önceki projemizde yaptığımız işlemleri pytorch kütüphanesi ile beraber ne kadar kolay yapabildiğimizi göstermektir.
# Bu yazdığımız 2.0, 10.0 sıfır gibi değerler bildiğimiz float değerleri (Göster amaçlı bu kadar sade seçildiler). 
# Pytorchta boyutlar otomatik olarak ayarlanıyor, bizim yaptığımız kütüphanede kendimizin girmesi gerekiyordu.
# x = torch.tensor([2.0]) -> Bir boyutlu, bir elemanlı bir matristir. Boyutu (1,) şeklindedir. Eleman sayısı birdir.
# x = torch.tensor([[2.0]]) -> İki boyutlu, bir satır ve bir sütundan oluşan bir matristir. Boyutu (1,1) şeklindedir. Eleman sayısı birdir.
# x = torch.tensor([[1.0, 2.0, 3.0]]) -> İki boyutlu, bir satır ve üç sütundan oluşan bir matristir. Boyutu (1,3) şeklindedir. Eleman sayısı üçtür.

import torch
# Girdi ve parametreleri tanımlıyoruz
x = torch.tensor([2.0]) # Bu sabit verimiz üstünde türev falan alınmayacak

# Ağırlıklarımızı ve biaslarımızı tanımlıyoruz
w  = torch.tensor([3.0], requires_grad=True)
b = torch.tensor([1.0], requires_grad=True)
# requires_grad=True parametremiz yaptığımız işlemleri tablo olarak kaydedilmesini sağlıyor. Bu sayede daha sonra bu tablodan geçmiş verileri çekerek geriye doğru yayılımda türev alacağız.

# İleri besleme
y = w * x + b       # y = 3.0 * 2.0 + 1.0 = 7.0

# Hedef değerimizi 10 olarak tanımlıyoruz
y_true = torch.tensor([10.0])

# Kayıp hesaplama
loss = (y - y_true) ** 2

print(f"Tahmin Edilen Değer: {y.item()}")
print(f"Kayıp (Loss): {loss.item()}")

# Geriye Yayılım
loss.backward() # Eskiden bunun için ayrıca bir sınıf yazardık, torch kütüphanesi ile beraber bir satır ile beraber hallediyoruz

# Hesaplanan Türevleri İnceleme
print(f"dL/dw (w'nin türevi): {w.grad.item()}") 
print(f"dL/db (b'nin türevi): {b.grad.item()}")
