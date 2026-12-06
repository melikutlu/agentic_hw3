# Assignment 3: Araç Kullanan Ajan için Pekiştirmeli Öğrenme (Mac + VS Code)

Öğrenci no / veritabanı seed'i: **2026776081**
Model: `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (PEFT), REINFORCE + hareketli ortalama baseline.
Colab gerekmez. Her şey tek bir Python programında (`assignment3.py`) çalışır. Program Mac'in GPU'sunu (MPS) otomatik kullanır.

## Klasördekiler

| Dosya | Ne işe yarar |
|---|---|
| `assignment3.py` | Ödevin tamamı: veritabanı, araçlar, sorular, ilk değerlendirme, REINFORCE eğitimi, son değerlendirme, rapor |
| `requirements.txt` | Gerekli Python paketleri |
| `.vscode/launch.json` | VS Code "Run and Debug" menüsü için hazır iki ayar: hızlı test ve tam çalıştırma |
| `.vscode/settings.json` | VS Code'un `.venv` ortamını otomatik seçmesini sağlar |

## Kurulum (bir kez yapılır)

1. **Python 3.11 veya 3.12 kur.** Terminalde `python3 --version` yaz. Sürüm 3.10'dan eskiyse python.org'dan macOS installer'ı indir ya da `brew install python@3.12` çalıştır.
2. **VS Code eklentisi:** Extensions bölümünden Microsoft'un **Python** eklentisini kur.
3. **Klasörü aç:** VS Code'da *File → Open Folder…* menüsünden bu `assignment3` klasörünü seç.
4. **Sanal ortamı kur:** VS Code'da *Terminal → New Terminal* aç ve şunları çalıştır:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Sağ alttaki Python sürümüne tıkla ve `.venv` yorumlayıcısını seç. `Cmd+Shift+P` ile *Python: Select Interpreter* komutunu da kullanabilirsin.

İlk çalıştırmada model Hugging Face'ten otomatik indirilir. Yaklaşık 1 GB'tır, giriş yapman gerekmez. Sonraki çalıştırmalarda önbellekten (`~/.cache/huggingface`) yüklenir.

## Çalıştırma

**Önce hızlı test (2–3 dk).** Her şeyin çalıştığını kontrol etmek için:
```bash
python assignment3.py --quick --out outputs_quick
```

**Sonra tam ödev (100 güncelleme):**
```bash
python assignment3.py
```
Terminal yerine VS Code'un sol tarafındaki **Run and Debug** (▷) menüsünden "Assignment 3 - FULL run" ayarını seçip yeşil oka da basabilirsin.

Süre tahmini: M5 MacBook Air'de toplam yaklaşık 20–45 dakika. Bunun büyük kısmını eğitim döngüsü alır. Çalışırken bilgisayar uyumasın: kapağı açık tut ya da terminalde `caffeinate -i python assignment3.py` kullan. Air'de fan olmadığı için ısınınca biraz yavaşlayabilir, bu normal.

Kullanışlı seçenekler:
```bash
python assignment3.py --batch-size 4 --lr 5e-5 --temperature 0.8   # varsayılanlar
python assignment3.py --device cpu                                   # MPS sorun çıkarırsa
python assignment3.py --gen-batch-size 4                             # bellek azsa
```

## Çıktılar (`outputs/` klasörü)

| Dosya | Ödevdeki karşılığı |
|---|---|
| `database.json`, `questions.json` | Kısım 1: 10 öğretim üyesi, 10 ders, 5 proje; 30 eğitim + 20 test sorusu ve referans cevaplar |
| `eval_before.json` | Kısım 2: eğitim öncesi doğruluk, ortalama araç çağrısı, geçersiz istek yüzdesi ve tüm diyaloglar |
| `training_log.csv` / `.jsonl`, `training_curves.png`, `training_samples.jsonl` | Kısım 3: eğitim logları ve grafikler |
| `final_lora_adapter/` | Kısım 3: kaydedilmiş son LoRA adaptörü |
| `eval_after.json`, `comparison.json`, `report.md` | Kısım 4: karşılaştırma tablosu, bir başarılı ve bir başarısız örnek |

`report.md` dosyasının sonunda bir **Explanation** bölümü var. Orayı, kendi çıkan sonuçlarına bakarak kendi cümlelerinle doldurman gerekiyor (aşağıda ipuçları var).

## Tasarım özeti (raporda anlatmak için)

**Veritabanı.** `random.Random(2026776081)` ile üretilir. Dersler hocayı yalnızca `instructor_id` ile, projeler lideri `lead_id` ile tutar. Hoca kayıtlarında da `teaches_course_id` vardır. Bu yüzden *"Which department does the instructor of Machine Learning belong to?"* gibi sorular çok adımlıdır: `search` → `read_record(C..)` → `read_record(F..)` → `answer`.

**Araçlar.**
- `search(query)`: anahtar kelimeleri tüm alanlarda arar. İsim, başlık veya ders kodundaki eşleşmeler 2 kat puan alır. En fazla 5 sonuç döner, her sonuç `ID | kısa açıklama` biçimindedir.
- `read_record(id)`: kaydın tamamını JSON olarak döndürür.

**İstek formatı.** Model her turda tek bir satır yazar: `search("...")`, `read_record("ID")` veya `answer("...")`. Bu kalıba uymayan satır, boş argüman ya da var olmayan ID **geçersiz istek** sayılır. Geçersiz istekler de araç çağrısı limitine (4) ve −0.05 cezasına dahildir. Hiç sonuç bulamayan bir arama ise geçerli sayılır. 4 çağrıdan sonra modelin tek bir hakkı kalır ve bu turda `answer(...)` yazması gerekir.

**Ödül.** Doğru cevap için +1, yanlış için 0. Her araç çağrısı için −0.05 düşülür. Cevap, normalize edilmiş referans cevabı içeriyorsa ve en fazla 15 kelimeyse doğru sayılır.

**REINFORCE.**
1. Etkileşimler gradyan tutulmadan üretilir (`torch.no_grad`, sıcaklık 0.8 ile örnekleme).
2. Aynı token dizisi gradyanlarla tekrar modelden geçirilir ve log-olasılıklar yeniden hesaplanır.
3. Kayıp yalnızca **asistanın ürettiği token'lar** üzerinden hesaplanır. Bunun için bir maske kullanılır: sistem mesajı, soru ve araç cevapları maskede 0'dır.
4. Kayıp: `loss = −(R − b) · Σ log π(token)`.
5. Baseline şöyle güncellenir: `b ← 0.9·b + 0.1·ortalama_ödül`.
6. AdamW ile 100 güncelleme yapılır, gradyan normu 1.0'da kırpılır ve yalnızca LoRA parametreleri eğitilir.

Log-olasılıklar örneklemedeki sıcaklıkla aynı şekilde (`logits / T`) hesaplanır. Böylece gradyan, örnekleme yapılan politikanın doğru gradyanı olur.

**Değerlendirme.** Eğitim öncesinde ve sonrasında aynı ayarlar kullanılır: greedy decoding, tur başına en fazla 64 token. LoRA'nın B matrisleri başlangıçta sıfır olduğu için eğitim öncesi değerlendirme, saf temel modelle aynı sonucu verir.

## Explanation bölümü için ipuçları

- 20 test sorusunda 1 soru %5 eder. Küçük değişimler gürültü olabilir, bunu belirt.
- Araç kullanımında ne değişti? Daha az geçersiz istek veya daha az/çok çağrı olabilir. Ödüldeki −0.05 ceza modeli daha az çağrı yapmaya iter. Bu, çok adımlı sorularda erken (yanlış) cevap vermeye yol açabilir.
- Başarılı örnek neden çalıştı? Örneğin model ID zincirini doğru takip etmiştir.
- Başarısız örnek neden başarısız oldu? Format hatası, yanlış ID, tek adımda durup tahmin etme veya limitin dolması gibi nedenler olabilir.
- Sınırlamalar: 0.5B'lik küçük model, yalnızca 30 eğitim sorusu, 100 gürültülü güncelleme, seyrek ödül ve KL cezası olmaması. Ödev metni de iyileşmenin garanti olmadığını söylüyor.

## Sorun giderme

- **`MPS backend out of memory`** hatası alırsan `--gen-batch-size 4` veya `--batch-size 2` ile çalıştır, diğer uygulamaları kapat.
- **`TypeError ... dtype`** hatası alırsan `pip install -U transformers` çalıştır (4.56 veya üstü gerekir).
- **Model indirilemiyorsa** internet bağlantını kontrol et. Gerekirse `huggingface-cli login` ile giriş yap; bu model için normalde gerekmez.
