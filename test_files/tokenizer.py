# Yapay zeka bizim yazıları anlayamaz. Bizde yazılarımızı parçalara bölüp bunlara sayı atıyoruz. Bunlara token diyoruz. Şimdi bu kod dosyasında yazı dosyalarını tokenlara dönüştürüp bunları birleştirip tekrar yazıya çevireceğiz. Bu sayede yapay zekaya yazılarımızı daha kolay anlatabileceğiz.

class HarfleriTokenDonustur:
    def __init__(self, text: str):
        self.chars = sorted(list(set(text))) # Yazıdaki benzersiz karakterleri alfabetik sıraya göre diziyoruz.
        self.vocab_size = len(self.chars) # Benzersiz karakter sayısını buluyoruz.
        self.stoi = {ch: i for i, ch in enumerate(self.chars)} # Karakter -> ID eşleştirme sözlüğü (stoi: string to inteeger)
        self.itos = {i : ch for i, ch in enumerate(self.chars)} # ID -> Karakter eşleştirme sözlüğü (itos: integer to string)
        # TODO: Buradaki sözlük oluşturma yapısını not almayı ve daha iyi kavramayı unutma!
    
    def encode(self, s: str):
        return[self.stoi[c] for c in s if c in self.stoi] # Yazıyı tokenlara dönüştürüyoruz. (Karakter -> ID)

    def decode(self, l: list):
        # return[self.itos[i] for i  in l if i in self.itos] # Bunu yazsaydık boşa liste oluşurdu çünkü bizim burada key değil value değerleri gerekir.
        return ''.join([self.itos[i] for i in l]) # 'a' ,'b' , 'c' yazan listemizi direkt 'abc' şeklinde birleşitiriyoruz. (ID -> Karakter)

    # TODO: Buradaki encode ve decode fonksiyonlarını not almayı ve daha iyi kavramayı unutma!


# Modül Testi
if __name__ == "__main__":
    # Örnek bir eğitim kümesi metni 
    egitim_metni = "yapay zeka ile mini gpt gelistiriyorum"

    # Tokenizer sınıfını başlatıyoruz
    tokenizer = HarfleriTokenDonustur(egitim_metni)

    # Çıkan değerleri yazdırıyoruz
    print(f"Benzersiz Karakter Sayısı (Vocab Size): {tokenizer.vocab_size}")
    print(f"Sözlükteki Karakterler: {tokenizer.chars}\n")

    # Metni sayılara çevirme (encode)
    ornek_metin = "mini gpt"
    tokenlar = tokenizer.encode(ornek_metin)
    print(f"'{ornek_metin}' metni tokenlara dönüştürüldü: {tokenlar}")

    # Sayıları metine çevirme (decode)
    indexler = tokenizer.decode(tokenlar)
    print(f"{tokenlar} tokenları metne dönüştürüldü: '{indexler}'")



