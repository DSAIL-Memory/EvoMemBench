# Devir notu — 24 Kasım 2026

> **Güncel durum için önce Bölüm 13'ü, sonra Bölüm 12, 11, 10 ve 9'u okuyun**
> (30 Kasım'daki gönderim ve oturum özeti; 24–25 Kasım gecesinin sonu; 25 Kasım saat 01:00
> dolayındaki güncelleme; 24 Kasım oturumunun sonu). Bölüm 1–8, 24 Kasım sabahındaki durumu
> anlatır; ayrıştıkları yerde sırasıyla Bölüm 12, 11, 10, 9 ve `WEEKLY_PLAN.md` Bölüm 0 geçerlidir.

Bu not, 21–23 Kasım oturumunda alınan kararları, yapılanları ve yapılacakları tek yerde toplar.
İş başka bir bilgisayardan sürdürülecek; o bilgisayarda bu oturumun sohbeti ve Claude'un yerel
hafızası olmayacak. Devam etmek için gereken her şey bu notta ve işaret ettiği dosyalarda.

Makale: "Read-time removal of superseded facts in agent memory using embedding geometry"
(Kutlu ve Özönder). Dergi: *Natural Language Processing* (Cambridge). Gönderim hedefi:
**14 Ocak 2027**.

## 1. Öbür bilgisayarda nasıl devam edilir

1. Depoyu al: `https://github.com/kutluege/EvoMemBench.git`, dal `claude/hnav-presentation-evidence`.
2. Claude Code'u depo kökünde aç ve "devam edelim" de. `CLAUDE.md` bu nota yönlendirir.
3. Okuma sırası: bu not → `WEEKLY_PLAN.md` Bölüm 0 (işin durduğu yer) ve Bölüm 8 (açık kararlar)
   → `YAPILANLAR.md`'nin son girişleri.

Depoyla birlikte **gelmeyen** şeyler:

| Ne | Durum | Ne yapılır |
|---|---|---|
| Claude'un yerel hafızası | Yalnız ilk bilgisayarda | İçindeki kurallar aşağıda Bölüm 2'de yazılı |
| `model_annotation/batches/stage2/` (492 parti, 8 MB) | `.gitignore`'da | Gerekirse `python hnav/labeling/audit_model_annotator.py batches --stage 2` yeniden üretir; etiket dosyaları depoda |
| NLI ön ölçümünün çift başına skorları | Bilerek işlenmedi | Betikler ve özet tablo `stage0_results/conflict_pairs/nli_preliminary/` altında; ölçüm makaledeki modelle yeniden yapılacak |
| Test ortamı | Yerel bir sanal ortamdı | `pytest` kurulu bir Python yeter; etiketleme araçlarının 44 testi: `pytest hnav/tests/test_audit_human_pilot.py hnav/tests/test_audit_model_annotator.py hnav/tests/test_audit_disagreement_review.py hnav/tests/test_audit_strict_review.py hnav/tests/test_strict_decision_table.py hnav/tests/test_audit_validation.py -q`. Bütün test takımı ayrıca `numpy` ve `scipy` ister |
| GPU makinesindeki sonuçlar (`hnav/_out/`) | Hiç depoda değildi | Değişiklik yok |
| LaTeX derleyicisi | İlk bilgisayarda yoktu | Makale kaynağı hiç `pdflatex` ile derlenmedi (plan, A1) |

Windows notu: betikleri `python -I` ile çalıştırırken konsol kodlaması yüzünden çıktı bozulabilir;
betiğin başına `sys.stdout.reconfigure(encoding="utf-8")` koymak yeter.

## 2. Çalışma kuralları (yeni oturumdaki Claude için)

- Yanıtlar Türkçe. Plan ve protokoller İngilizce, kayıt (`YAPILANLAR.md`) Türkçe.
- **Commit:** her işten sonra, `Paper:` ya da `Audit:` önekiyle. Git kimliği bu depoda
  ayarlı değilse komut başına şu bayraklarla: `-c user.name="Ege" -c
  user.email="69218899+kutluege@users.noreply.github.com"`. Git ayarı değiştirilmez; yazarın
  kişisel e-postası commit'e ya da dış bir servise yazılmaz.
- **Push:** depo herkese açık. Yalnızca yazar o an açıkça isterse push edilir.
- **Altın veri seti değişmez.** `gold_conflict_dataset.jsonl.gz` ve donmuş katman sayıları
  (core 2.388, fork 282, rejected 12, discovered 105, negative 51.782) yeniden üretilmez; yeni
  etiketler yanına eklenir.
- **NLI skoru hiçbir etiketleyiciye gösterilmez,** insan ya da model. Yöntemin doğrulayıcısı NLI.
- **Hiçbir etiket, olduğundan başka bir kaynağa ait gibi yazılmaz.** Model etiketi "insan" ya da
  "altın" diye geçmez.
- **Cevaplayıcı model koşuları bu depodaki alt ajanlarla yapılmaz:** alt ajanlar `CLAUDE.md`'yi
  görür (benchmark'ın kuralı orada yazılı) ve altın cevapları açabilir.
- Biten ve denetlenen iş `YAPILANLAR.md`'ye, işin güncel durumu `WEEKLY_PLAN.md` Bölüm 0'a yazılır.

## 3. Kararlar

### 22 Kasım

- **Dergi:** *Natural Language Processing* (Cambridge). Gönderim kaynağı
  `paper/nlp_cambridge/main_nlp.tex`.
- **İnsan pilotu:** ayrıştırıcı ile GPT-5 mini'nin ayrıştığı katmanlardan 50 çift ve 10 kontrol
  çifti, altı alan, kör.
- **Model etiketleyici:** insan etiketlerinden yazılan yönergeyle Claude Fable 5.2 kalan bütün
  çiftleri etiketler. 60 çiftin 20'si sınama için ayrı tutulur; geçme ölçütü koşudan önce
  sabitlenir (`update_conflict` için 0,85, diğer alanlar için 0,80). İşçiler paralel alt ajanlar,
  effort medium. "Eğitildi" değil "kalibre edildi" denir: modelin ağırlıkları değişmedi.

### 23 Kasım

- **İddialar** beş başlıkta toplandı (C1–C5); ayrıntı `WEEKLY_PLAN.md` Bölüm 1:
  - C1 sorun: küçük modeller eski değeri okuyor;
  - C2 yöntem ve maliyet: sürüm çiftleri yalnızca gömme geometrisinden, dil modellerinden daha
    hızlı ve ucuza bulunuyor;
  - C3 etki: filtreyle küçük model, çok daha büyük bir model kadar iyi cevap veriyor;
  - C4 kapsam: yöntem çelişkiyi değil, yerini almayı yakalıyor;
  - C5 kaynak: FactConsolidation görevine iki ek (çift veri seti ve olgu-ayrık test seti).
- **LLM karşılaştırması iki düzeyde yapılacak:** uçtan uca (üretici "çıkar ve en yeniyi tut"
  filtresi) ve çift düzeyinde (GPT-5 mini ve Fable 5.2'nin etiket doğruluğu ve maliyeti).
- **Performans iddiası** "LLM filtresiyle aynı ya da daha iyi" diye kurulmayacak; "filtreli küçük
  model, büyük modele yakın" diye kurulacak. Makalede ölçülmüş olan: filtreli Qwen3-4B, filtresiz
  Qwen3.5-9B'ye eşit ya da üstün (77'ye 39, 77'ye 61, 56'ya 51). Büyük model için aynı düzenekte
  yeni koşu gerekiyor.
- **Büyük model koşusu API ile değil, yazarın Claude Code aboneliğiyle** yapılacak: depo dışında
  boş bir klasörden tek seferlik `claude -p` çağrıları, sistem istemi benchmark'ınkiyle
  değiştirilmiş, araçlar kapalı. Hangi model olacağı açık (Bölüm 6).
- **"EvoMemBench'i geliştiriyoruz" denmeyecek;** katkı, MemoryAgentBench'in FactConsolidation
  görevine iki ek olarak yazılacak.
- **İki insan etiketleyici yazarların kendisi** (Ege Kutlu ve ortak yazar), yaklaşık 200 cümle
  çifti. Makalede açıkça yazılacak.
- **Takvim bir hafta kaydı;** gönderim 14 Ocak 2027.
- **`strict_conflict` tanımı** (yazarın kararı): "iki cümle aynı anda doğru olamaz"ı ölçecek.
  `update_conflict` evet ise ve (a) ilişki tek değerliyse ya da (b) ilişki çok değerli olsa bile
  iki değer birlikte geçerli olamıyorsa evet. **Bu karar henüz uygulanmadı ve yeniden açık:**
  yazar ertesi sayfada farklı bir okuma gördü; Bölüm 6'daki ilk karar.
- **NLI etiketin kaynağı olmayacak,** karşılaştırılan sistem olacak. `strict_conflict` NLI'a
  göre tanımlanırsa `update_conflict` ile aynı etikete döner ve yöntem kendi bileşeniyle
  ölçülmüş olur.
- **NLI modelini eğitmek bu makaleye girmeyecek;** gelecek iş. Bu veriyle eğitilen model şablon
  ezberler ve "şema yok" iddiasını zayıflatır.
- **Etiketleme bir protokole bağlandı:** insan tohumu, modelle ölçekleme, ayrışmaların insan
  incelemesi, iki etiketleyiciyle bağımsız denetim (`paper/PROTOCOL_ANNOTATION.md`).
- **İnsan sayfalarının kaynağı** (yazarın beyanı): 60 çiftlik pilot ve 40 çiftlik ayrışma
  sayfasını yazar kendisi doldurdu. *[Düzeltme, 24 Kasım: pilotu ortak yazar Şener Özönder,
  ayrışma sayfasını birinci yazar doldurdu; bkz. `YAPILANLAR.md`, 24 Kasım.]* `strict_conflict` sayfasının ilk 12 satırı yazarın, kalan 91
  satırı bir modele doldurtuldu; o sayfa hiçbir şey için kullanılmıyor.
- **`strict_conflict` çift çift etiketlenmeyecek, kuralla belirlenecek:** yazarlar bir karar
  tablosu doldurur, kod uygular; model yalnızca çift düzeyinde yargı gereken yerde çalışır.
- **Kör doğrulamada iki soru sorulacak** (`update_conflict`, `strict_conflict`) ve sayfa çift
  başına süreyi kaydedecek.
- **Ana analiz donmuş altınla kalacak;** insan hakemli etiketler ayrı bir dosya ve duyarlılık
  analizi olarak girecek.

## 4. Yapılanlar ve bulgular

Ayrıntı ve dosya yolları `YAPILANLAR.md`'de; burada özet.

| İş | Sonuç |
|---|---|
| İnsan pilotu, 60 çift | Tartışmalı 50 çiftin 38'inde yazar ayrıştırıcıdan, 12'sinde GPT-5 mini'den yana; 10 kontrolde ikisiyle de aynı |
| Ayrı tutulan 20 çiftte model sınaması | `update_conflict` 20/20; altı alanın tamamı 19/20; ölçüt geçildi |
| Model etiketleme, 54.509 çift | 91 işçi, yaklaşık 25 dakika, yaklaşık 10 milyon token; bütün dosyalar geçerli |
| Tutarlılık | 4.920 gizli tekrarın hepsi aynı etiketi aldı; birden çok kez etiketlenen 7.092 metnin 7.091'i aynı |
| Altın ile model ayrışması | `update_conflict` için 57 çift kimliği, 40 ayrı cümle çifti |
| Ayrışmaların insan incelemesi | Yazar 57'nin 56'sında modelden yana; görmediği 30 metinde 29 |
| Altının iç tutarsızlığı | 5 cümle çifti farklı alt kümelerde zıt altın etiket taşıyor |
| Yinelenme | 54.529 etiketli satır 47.052 ayrı cümle çifti |
| Birleşik etiket (hesaplandı, dosyaya yazılmadı) | Modelden 1 çiftte, donmuş altından 65 çiftte ayrılıyor; 36'sı değerlendirme kümesinde (5.340'ta) |
| `strict_conflict` sayfasının denetimi | Yanıt yalnızca ilişkiye bağlı; yazarın kararıyla ve yönergeyle çelişen 7 satır; sayfa kullanılmıyor |
| NLI ön ölçümü (makaledeki model değil) | Aynı özne ve ilişkideki 1.692 çiftin 1.684'ünde "çelişki", tek ve çok değerli ayrımı yok; farklı özneli 150 negatifin 106'sında da "çelişki" |

İlk ölçütte bulunan beş belirsizlik (tartışmalı katmanların kaynağı): birlikte var olabilen
değerler "bağdaşır" mı; bağlam ne zaman örtüşmez; "aynı varlık" yazıldığı gibi özne mi; hangi
unvanlar aynı ilişki; `strict_conflict`'in iki ayrı tanımı.

Yazılan araçlar (hepsi `hnav/labeling/` altında, testleriyle): `audit_human_pilot.py`,
`audit_model_annotator.py`, `audit_disagreement_review.py`, `audit_strict_review.py`,
`strict_decision_table.py`, `audit_validation.py`.

Yazılan belgeler: `paper/PROTOCOL_ANNOTATION.md` (taslak v0.1), `paper/RUBRIC_V2.md` (taslak),
`paper/PROTOCOL_GENERALISATION_ADDITIONS.md` (taslak), `paper/journal/WEEKLY_PLAN.md`,
`paper/journal/YAPILANLAR.md`.

## 5. Yapılacaklar

### Önce yazarlar (sırayla)

1. **Karar tablosunu doldurmak.** `stage0_results/conflict_pairs/strict_review/DECISION_TABLE.md`
   okunur, `decision_table.csv` doldurulur: altı kural kararı (D1–D6) ve 40 ilişki. Asıl soru D4.
2. **Ölçütün ikinci sürümünü onaylamak.** `paper/RUBRIC_V2.md` içindeki dört seçim: [R1] iki
   ifade tek ilişki mi, [R2] unvanlar, [R3] kapsama tanımı (bluegrass / country çifti buna bağlı),
   [R4] bilinmeyen kapsama.
3. **İki protokolü ortak yazarla onaylayıp 26 Kasım'da kaydetmek.** Genelleme protokolüne ekler
   birleştirilir ve beş değer sabitlenir: `[MODEL]`, `[ENCODER]`, `[HARDWARE]`, `[HOSTED]`,
   `[MARGIN]`. Her birinin yanında öneri var.
4. **Büyük modeli seçmek** ve aboneliğin otomatik koşuya (model başına yaklaşık 1.800 çağrı) izin
   verip vermediğine bakmak.
5. **Dergiye e-postayı göndermek** (kelime sınırı neyi sayıyor, hakem önerisi soruluyor mu).
6. **Ana metin bütçesi etiketleri, yöntemin adı, bundan sonraki push'lar.**

### Sonra Claude (yukarıdakilere bağlı)

- Karar tablosu dolunca: `strict_conflict`'i tablodan türetmek; D4 "evet" ise yaklaşık 708 cümle
  çiftinde, ilişkiye göre partilerle ve her değerin dönemini gerekçe yazdırarak model koşusu.
- Ölçüt onaylanınca: Türkçe çevirisiyle birlikte son hâlini yazmak, doğrulama örneklemini çekmek
  (kuru koşuda 150 cümle çifti; 50 test seti çifti sonra eklenir) ve sayfayı üretmek.
- Kayıttan sonra, 1. hafta: olgu-ayrık test setini ve kalibrasyon bölmesini kurmak; büyük model
  için komut satırı koşucusunu yazıp on soruluk deneme yapmak.
- 4.–5. hafta: uyum raporu, hakemli etiket dosyası, nihai veri tablosu ve veri kartı.

### Haftalar (ayrıntı `WEEKLY_PLAN.md` Bölüm 4)

| Hafta | Tarih | İş | Kapı |
|---|---|---|---|
| 0 | 23–25 Kas | Ölçüt, protokol metni, dergiye e-posta, karar tablosu | — |
| 1 | 26 Kas – 2 Ara | Protokol kaydı, test ve kalibrasyon setleri, doğrulama örneklemi | Kayıt veri üretiminden önce |
| 2 | 3–9 Ara | Olgu denetimleri, aktarım, büyük model koşusu | Çerçeve kararı: 9 Aralık |
| 3 | 10–16 Ara | Baseline'lar, çift düzeyinde tablo, etiketleme biter | İlk tablolar makalede |
| 4 | 17–23 Ara | Maliyet, uyum raporu, üretici karşılaştırıcı | Metin 11.100 kelimeye iner |
| 5 | 24–30 Ara | Doğrulama, nihai veri seti, veri yayını hazırlığı | Deney dondurma: 30 Aralık |
| 6 | 31 Ara – 6 Oca | Yeniden yazım | Taslak ortak yazara: 4 Ocak |
| 7 | 7–13 Oca | Yeniden üretilebilirlik, gönderim | Karar: 11 Ocak; gönderim: 14 Ocak |

## 6. Açık kararlar

1. **`strict_conflict` kuralı.** Karar tablosundaki D4: çok değerli bir ilişkide birbirini
   dışlayan iki değer (ABD ve antik Roma vatandaşlığı) katı çatışma mı, yoksa yalnızca ilişki mi
   belirler? 23 Kasım kararı "evet" diyordu; yazar emin olamadığını söyledi.
2. **Büyük model:** Sonnet 5.5 ve ikinci nokta olarak Haiku 5.5 (öneri), ya da yalnızca Haiku 5.5.
3. **"Karşılaştırılabilir" için sınır:** öneri 5 puan.
4. **Protokoldeki yer tutucular:** `[MODEL]`, `[ENCODER]`, `[HARDWARE]`.
5. **Yöntemin adı** (9 Aralık toplantısı).
6. **Gönderim günü ön baskı** yayımlanacak mı (7. hafta).

## 7. Dosya haritası

| Yol | Ne |
|---|---|
| `paper/journal/WEEKLY_PLAN.md` | Plan: Bölüm 0 durum, Bölüm 1 iddialar, Bölüm 4 haftalar, Bölüm 8 açık kararlar |
| `paper/journal/YAPILANLAR.md` | Biten işlerin tarihli kaydı |
| `paper/journal/READINESS_PLAN.md` | Derginin ne beklediğine dair araştırma |
| `paper/journal/WEEKLY_PLAN_NOTES.md` | Eski notlar ve iş kalemi kimlikleri; planla ayrışırsa plan geçerli |
| `paper/PROTOCOL_ANNOTATION.md` | Etiketleme protokolü, taslak |
| `paper/PROTOCOL_GENERALISATION.md`, `…_ADDITIONS.md` | Genelleme protokolü ve kayıttan önce eklenecekler |
| `paper/RUBRIC_V2.md` | Etiketleyici yönergesinin ikinci sürümü, taslak |
| `paper/nlp_cambridge/main_nlp.tex` | Makalenin kaynağı |
| `stage0_results/conflict_pairs/human_pilot/` | 60 çiftlik pilot: sayfa, doldurulmuş dosya, özet |
| `stage0_results/conflict_pairs/model_annotation/` | Model etiketleri (`MODEL_LABELS.csv`), partiler, özet, koşu kaydı |
| `stage0_results/conflict_pairs/disagreement_review/` | 40 cümle çiftlik ayrışma incelemesi |
| `stage0_results/conflict_pairs/strict_review/` | Kullanılmayan referans sayfası, denetimi, **karar tablosu** |
| `stage0_results/conflict_pairs/nli_preliminary/` | NLI ön ölçümünün betikleri ve özeti |
| `.claude/skills/pair-labelling/SKILL.md` | Modelin izlediği ilk yönerge |

## 8. Makalede söylenmeyecekler ve bilinen zayıflıklar

- Veri setinin insan etiketli olduğu, model etiketlerinin altın olduğu, etiketleyicilerin
  yazarlardan bağımsız olduğu söylenmez.
- 1.–4. aşamalar önceden kayıtlı değildi; yalnızca sınama ölçütü koşudan önce sabitlenmişti.
- Model birinci yazarın etiketlerine göre kalibre edildi; onunla uyumu bağımsız kanıt değil.
  Bağımsız kanıt ikinci etiketleyiciden gelecek. *[Düzeltme, 24 Kasım: model ortak yazarın
  pilot etiketlerine göre kalibre edildi; bağımsız olan birinci yazarın etiketleri.]*
- Model işçilerinin körlüğü talimata dayanıyor; depoda çalıştılar ve büyük olasılıkla
  `CLAUDE.md`'yi gördüler (çift düzeyinde etiket içermiyor, etiket kurallarını anlatıyor).
- İki insan sayfasında çift başına süre kaydı yok; yazarın doldurduğu, kendi beyanına dayanıyor.
- NLI ile ilgili hiçbir şey, ölçüm makaledeki modelle tekrarlanmadan yazılmaz.
- Büyük model filtreli küçük modelin epey önünde çıkabilir; o durumda iddia "aradaki farkın şu
  kadarını kapatıyor" olur.

## 9. 24 Kasım oturumunun sonu (ikinci bilgisayar)

**Nasıl devam edilir.** Depo kökünde Claude Code'u aç, "devam edelim" de. Okuma sırası: bu
bölüm → `WEEKLY_PLAN.md` Bölüm 0 → `YAPILANLAR.md`'nin 24 Kasım girişleri.

**Bu bilgisayara özgü olanlar**

- Bugünkü commit'ler yalnızca bu bilgisayarda; push edilmedi. Yazar isterse edilir.
- Commit kimliği: `-c user.name="Ege" -c user.email="69218899+kutluege@users.noreply.github.com"`.
- `pytest` kurulu değil. Testler şu biçimde koşulur:
  `uv run --no-project --with pytest --with numpy python -m pytest -p no:cacheprovider <dosyalar> -q`
  (ağır komutlar `~/.claude/skills/makine-koruma/scripts/heavy pytest -- …` ile).
- Benchmark parçalayıcısı gereken işler için: `uv run --no-project --with nltk --with tiktoken
  --with numpy python …`.
- Alt ajanlar: yazar paralel Fable 5.2 alt ajanlarını, effort medium ile istiyor.

**Bugün alınan kararlar (birinci yazar; ortak yazarın onayı bekliyor)**

- `strict_conflict` ilişkiye göre, karar tablosuyla belirlenir: tanım gereği ya da olağan
  durumda tek değer alan ilişkiler evet, birden çok değerin olağan olduğu ilişkiler hayır.
  Tek başına doğru olamayacak bir cümle katı çatışma yaratmaz. "Özgün dil" ve "ilk yayıncı" hayır.
- Ölçüt v2: iki ifade zorunlu olarak aynı şeyi söylüyorsa aynı özelliktir ("written in the
  language of" = "original language of"); kapsama parçası, türü, kolu ya da mezhebi; bilinmeyen
  durumda "emin değilim" ve o çift insan etiketi almaz.
- Pilot sayfayı ortak yazar Şener Özönder, ayrışma sayfasını birinci yazar doldurdu; model
  ortak yazarın etiketlerine göre kalibre edildi.
- Yeni test seti: 10 görülmüş ve 10 yeni ilişki (liste `PROTOCOL_TESTSET_DESIGN.md` §1);
  çelişkili olguların yarısı aynı kalıpla, yarısı farklı kalıpla; yeniden yazımda yalnız sözcük
  ve cümle yapısı değişir, dolaylı anlatım yok; özneler kurgusal, değerler gerçek.

**Hazır olan ama koşulmayan**

| Ne | Nerede | Neyi bekliyor |
|---|---|---|
| Test seti ve kalibrasyon üreticisi | `hnav/labeling/genset/` | protokol kaydı, yeniden yazan modelin seçimi |
| Barındırılan model koşucusu | `hnav/stage1/hosted_reference.py` | model seçimi, on soruluk deneme (düz terminalden) |
| NLI ölçümü | `hnav/labeling/nli_measurement.py` | GPU makinesi |
| İkinci doğrulama sayfası | `stage0_results/conflict_pairs/validation_round2/` | kullanılmadı |

**Sıradaki adımlar** `WEEKLY_PLAN.md` Bölüm 0'da: önce yazarların kapatacağı kararlar, sonra
kayıt, sonra koşular (komutlarıyla).

## 10. 25 Kasım, saat 01:00 dolayı (ikinci bilgisayar)

**Nasıl devam edilir.** Okuma sırası: bu bölüm → `WEEKLY_PLAN.md` Bölüm 0 ve Bölüm 8 →
`YAPILANLAR.md`'nin 25 Kasım girişleri. Bölüm 9'daki "bu bilgisayara özgü olanlar" (commit
kimliği, testlerin nasıl koşulduğu, alt ajan tercihi) aynen geçerli.

**Bugün alınan kararlar (birinci yazar; protokol dosyalarına yazıldı)**

- `[PARAPHRASER]`: Claude Sonnet 5.5, effort high. Depolar paralel yeniden yazılabilir (depo
  başına bir süreç). Yeniden yazım arka ucunda (`hnav/labeling/genset/paraphrase.py`,
  claude-cli) effort seçeneği yok; ilk deneme çağrısından önce eklenmeli.
- `[HOSTED]`: Claude Opus 5.5, effort medium, tek model; Sonnet 5.5 ve Haiku 5.5 önerisi geri
  çekildi. Açık: aboneliğin kullanım sınırları koşuya yetiyor mu; on soruluk denemeden okunacak.
- `[ENCODER]` (ikinci kodlayıcı): bge-m3.
- Yön: yöntem, denetimin başarısız olacağını gösterdiği yerlerde kayıttan önce iyileştirilecek;
  eşik sabit bir sayı olmayacak, setin kendi kosinüs dağılımından belirlenecek; test setinde
  değeri kişi olan ilişkilerin payı azaltılacak.
- **GPU makinesindeki iş sonraki GPU oturumunda (GPU günü) başlıyor** (tarihi belirli değil; Bölüm 11).

**Protokol 26 Kasım'da kaydedilmiyor.** Bölüm 5 ve Bölüm 9'daki "26 Kasım'da kayıt" artık
geçerli değil; yeni tarih aşağıdaki ilk önerinin yanıtına bağlı.

**Yanıt bekleyenler (oturumun önerileri; hiçbiri karar değil)**

1. **Kayıttan önce bir geliştirme aşaması.** Kendi tohumları ve adlarıyla, test setine hiç
   girmeyen ve böyle beyan edilen geliştirme depoları; GPU makinesinde ölçümler (ham ve
   beyazlatılmış kosinüs dağılımları, NLI geçme oranları, iki yerel modelin kurgusal öznelerdeki
   yerel doğruluğu; sonuncusu H1 sorusunu da yanıtlar); düzeltme adayları yalnız geliştirme
   verisinde ve eski kalibrasyon depolarında (6K, 32K) denenir: kuralla seçilen, daha geniş
   ızgarada ve/veya deponun kendi dağılımına göre eşik; silme yalnız sonraki bir kayda doğrudan
   doğrulanmış kenar varsa (zincir üzerinden değil); kişi değerli ilişkiler benchmark'taki paya
   (20'de 6; yöntemin başarısına bakmayan bir kuralla, benchmark'ta en sık geçen üçü kalır);
   farklı sözlerle yazılmış çiftler için önce ölçüm. Sonra yöntem dondurulur, protokol
   kaydedilir, test bir kez koşulur. Bedeli: kayıt 26 Kasım'dan yaklaşık bir hafta kayar
   (tahmin, tarih değil); eski depolardaki silme planları yeniden hesaplanır, cevaplama
   koşuları yalnız planın değiştiği yerde yinelenir.
2. **Barındırılan modelin puanlaması.** Ana puan: yanıtın ilk satırının ilk on sözcüğünde
   benchmark'ın alt dizgi puanlayıcısı (yerel modellerdeki gibi). Ek olarak her modele
   uygulanan "katı" puan: yanıt yeni değeri içeriyor ve eskiyen değeri içermiyorsa doğru.
   Birinci yazar, iki değeri birden söyleyen yanıtın doğru sayılmaması gerektiğini belirtti;
   katı puan bunu yazıya dökmenin önerilen yolu.
3. **`[MODEL]`** (üretici karşılaştırıcı): Qwen3-4B, yalnız yeni test deposunda (oturumun
   görüşü: karşılaştırıcı gerekli; eski depolarda bunun için yeniden koşu gerekmez).
   **`[MARGIN]`:** 5 puan. **`[HARDWARE]`:** GPU makinesinin adı ve kartı birinci yazardan
   bekleniyor.
4. **H1:** deneme, karma depo ya da tasarım olduğu gibi. Geliştirme aşamasındaki yerel
   doğruluk ölçümü o denemedir.
5. **Kayıt düzeyindeki sayfa ve üç tutarsızlık** için çözüm önerileri ile denetimin gösterdiği
   protokol boşlukları: `paper/PROTOCOL_GENERALISATION_ADDITIONS.md`, 25 Kasım tarihli iki bölüm.
6. **Etiket tarafı.** Ortak yazarın ölçüt v2 ve karar tablosu onayı, birinci yazarın ileteceği
   tarihli bir mesaj olarak gelecek. Sunulan ama kararlaştırılmayan seçenek: ikinci doğrulama
   sayfasını (150 yeni çift, çekilmiş durumda) iki yazarın da sayfanın kendisinde doldurması.

**Denetimin başlıca bulguları** `WEEKLY_PLAN.md` Bölüm 0'da ve
`paper/PROTOCOL_GENERALISATION_ADDITIONS.md` içinde ("Findings of the design audit of
25 November"). İki denetim de yalnız okumaydı; model koşulmadı, kayıt üretilmedi.

**İlk doğrulama sayfası.** Nasıl doldurulduğunu anlatan geçerli metin
`paper/PROTOCOL_ANNOTATION.md` §6 madde 12'dir; başka bir yerde yeniden anlatılmaz, o metne
işaret edilir.

**Commit ve push.** 24 ve 25 Kasım commit'leri yalnız bu bilgisayarda; push edilmedi. Yazar o
an açıkça isterse edilir. Bölüm 6'daki açık kararlar listesi eskidi; güncel liste
`WEEKLY_PLAN.md` Bölüm 8.

## 11. 24–25 Kasım gecesinin sonu (25 Kasım, saat 02:30 dolayı; ikinci bilgisayar)

**Nasıl devam edilir.** Okuma sırası: bu bölüm → `WEEKLY_PLAN.md` Bölüm 0 ve Bölüm 8 →
`pipelines/DEV_DAY_RUNBOOK.md` (GPU gününün sırası, komutlarıyla) → `YAPILANLAR.md`'nin
"2026-11-25, gecenin devamı" bölümü. Ayrıntı gerektiğinde: `stage0_results/dev_method/`
altındaki özet dosyaları, `stage0_results/genset_dev/README.md`,
`paper/PROTOCOL_GENERALISATION_ADDITIONS.md`'nin son iki bölümü ve
`paper/PROTOCOL_TESTSET_DESIGN.md` §9. Bölüm 9'daki commit kimliği ve alt ajan tercihi aynen
geçerli.

**Tarihler üzerine not.** Bu gece oturumu 25 Kasım'ın ilk saatlerinde yapıldı (yaklaşık
00:45–02:30). O saatlerin yerel commit'leri yayımlanmadı; içerikleri 30 Kasım'da birkaç commit
olarak gönderildi (Bölüm 12), bu yüzden `git log`'daki commit tarihleri işlerin tarihini
göstermez; işlerin tarihleri bu notta ve `YAPILANLAR.md`'dedir.

**Ne değişti (birinci yazarın kararı, 25 Kasım'ın ilk saatleri).** Bölüm 10'da öneri olarak duran
geliştirme aşaması kararlaştırıldı: kayıttan önce yapılır; GPU işi sonraki GPU oturumunda (GPU günü; tarihi belirli değil: birinci yazar 25 Kasım'da saat 01:00 dolayında "yarın" dedi). Hedef, yöntemin
yeni sette çalışması; bu bir hedeftir, yeniden yazılmış metinde henüz hiçbir şey ölçülmedi.
Kayıt tarihi belirlenmedi; geliştirme aşamasını izler.

**Testler.** Bu bilgisayarda bütün takımın çalışan biçimi, parçalayıcının paketleriyle:

    ~/.claude/skills/makine-koruma/scripts/heavy pytest -- uv run --no-project --with pytest --with numpy --with scikit-learn --with nltk --with tiktoken python -m pytest -p no:cacheprovider hnav/tests/ -q

Gece, ölçüm betiğinin 25 testi eklenmeden önce 1.356 geçti, 3 atlandı. GPU makinesinde düz
`pytest hnav/tests/ -q` kullanılır (günün sırasındaki 1. adım).

**Commit ve push.** Gecenin commit'leri (24 ve 25 Kasım'ınkilerle birlikte) yalnız bu
bilgisayarda; hiçbiri gönderilmedi. GPU makinesindeki 1. adım `git pull` olduğu için, o
makinede çalışmadan önce push gerekir; push yalnız yazar o an açıkça isterse yapılır.

**Yöntemin varsayılan davranışı değişmedi.** Gecede yazılan her kural bir seçenektir ve
varsayılanı depodaki çıktıları aynen üretir: `ReadGate(deletion_rule=…)` varsayılanı
`component` (bugünkü kural); depoya göreli benzerlik, yalıtım korumaları ve kimlik adayları
yalnız geliştirme betiklerinden çağrılır; depodaki artefakt aynı parmak iziyle (`335b4540…`)
yüklenir. Hiçbir aday yönteme alınmadı; hangisinin kalacağı GPU günü ölçümlerinden sonra
kararlaştırılır.

**Yeni yerler**

| Ne | Nerede |
|---|---|
| Silme kuralları | `hnav/core/supersession.py`; `stage0_results/dev_method/rule_replay/` |
| Depoya göreli benzerlik, eşik seçimi | `hnav/core/local_scaling.py`, `hnav/stage1/select_threshold_rule.py`; `dev_method/scaling/` |
| İkisi birlikte, yalıtım korumaları | `hnav/core/pair_isolation.py`; `dev_method/combined/` |
| Kimlik adayları (yalnız benzetim) | `hnav/geometry_filter/identity_candidates.py`, `synthetic_bed.py`; `dev_method/synthetic_bed/` |
| Ayrıştırıcısız yeniden uydurma | `hnav/geometry_filter/construction_labels.py`, `refit_from_labels.py` |
| GPU günü ölçümü | `hnav/stage1/dev_measure.py`; sıra `pipelines/DEV_DAY_RUNBOOK.md` |
| Üretilen depoyu benchmark hattından geçirme | `pipelines/dev_store/`, `pipelines/_shared/custom_store.py`; `pipelines/DEV_STORE_RUNBOOK.md` |
| Geliştirme depoları (plan) ve yeniden yazım komutları | `stage0_results/genset_dev/` |
| Katı puan | `hnav/stage1/strict_score.py`; `stage0_results/strict_score/` |

**GPU gününde kimin ne yapacağı.** Yeniden yazımı (önce `dev1` denemesi, sonra `dev2` ve kalıp
ikizleri; Sonnet 5.5, effort high) birinci yazar düz bir terminalden, ajan oturumu dışında
yapar; komutlar `stage0_results/genset_dev/README.md` içinde. Geri kalan adımlar GPU
makinesinde, `pipelines/DEV_DAY_RUNBOOK.md` sırasıyla. İlk ölçüm, iki yerel modelin geliştirme
deposundaki yerel ve oracle koşusudur; tasarım hakkındaki kararı, protokol eklerinde önceden
yazılan (öneri hâlindeki) kural verir. Bir adayın tutulma ölçütü üç sayıdır: geliştirme
verisinde ve sh_6k/sh_32k'da zararlı silme yok; sh_6k/sh_32k'da geri çağırma bugünkü yöntemin
altına düşmüyor; yeniden yazılmış geliştirme çiftlerinde geri çağırma artıyor.

**Bekleyen kararlar (birinci yazar)** — güncel liste `WEEKLY_PLAN.md` Bölüm 8:

1. Etiket tarafı: ortak yazarın ölçüt v2 ve karar tablosu onayı (tarihli mesaj); ikinci
   doğrulama sayfasının sayfada doldurulması seçeneği kararlaştırılmadı.
2. Puanlama: ana puan kesilmiş yanıtta benchmark puanlayıcısı, yanında katı puan (öneri).
3. `[MARGIN]` 5 puan (öneri); `[MODEL]` Qwen3-4B (öneri); `[HARDWARE]` (GPU makinesinin adı ve
   kartı).
4. Kayıt düzeyindeki sayfa ve üç protokol tutarsızlığı için önerilen çözümler.
5. İlişkiler: görülmüş ilişkiler artık 4 tek değerli / 6 çok değerli; kan grubu havuzu dört
   değere indi (ilişki değiştirilsin mi?); havuzlara bir göz atılması (hiçbir girdi bir
   kaynağa karşı denetlenmedi).
6. Montaj, soru sorulan anahtarların kayıtlarını parça sınırlarından uzağa taşısın mı.
7. H1'in açıklık olarak yazılması ve gerçek özne katmanı (GPU gününün ilk ölçümünden sonra).
8. Kayıt tarihi: belirlenmedi.

**Yeni gelenin yanlış anlayacağı şeyler**

- **Geliştirme depoları kayıtlı depolar değildir.** `dev1`–`dev9`, tohumlar
  2026112501–2026112509, bölme `dev`; özneleri ayrılmış bir ad bölümünden, ilişkileri ve
  değerleri yalnız kalibrasyon tarafından. Üzerlerinde serbestçe bakılır, uydurulur, ölçülür;
  hiçbir sayıları makalenin sonucu değildir. Kayıtlı depoların tohumları başka (test
  2026112601; kalibrasyon 2026112611–2026112614) ve `--registered-commit` olmadan reddedilir;
  üretici geliştirme tohumunu kayıtlı bölmede, kayıtlı tohumu geliştirme bölmesinde kabul
  etmez. Kayıtlı bir depodan hâlâ tek kayıt yok ve protokol kaydedilmeden olmayacak.
- **Şu an yalnız plan var.** `stage0_results/genset_dev/dev1/` ve `dev2/` içindeki dosyalar
  kalıp cümlelerdir; hiçbir kayıt yeniden yazılmadı, istemcinin yalıtım bayrakları ve
  `--effort` gerçek çağrıyla hiç denenmedi.
- **sh_64k hiçbir seçim için kullanılmaz** (sh_262k da). Aday seçimi, eşik, kural, yeniden
  uydurma: hepsi yalnız geliştirme depolarında ve sh_6k/sh_32k'da. `dev_measure.py` ikisini de
  reddeder. Gecede sh_64k'ya dokunan tek iş, depodaki sh_64k yanıtlarının katı puanla yeniden
  puanlanmasıdır; bu raporlamadır.
- **Gecenin sayıları vekil sayılardır.** sh_6k ve sh_32k, kalıp cümleler, ham kosinüs,
  doğrulama için "aynı ilişkideki her çift geçer" en kötü durum vekili, grafik bir sorunun
  sayfasında değil bütün depoda. Yön gösterirler; gerçek eleğin (beyazlatılmış kosinüs, yuva
  sondası, NLI) sonucu değildirler ve bir koşunun `n_suppressed_*` sayılarıyla
  karşılaştırılamazlar. Yöntemin donmuş çalışma noktası kampanyada bu iki depoda zararlı
  silme yapmamıştı; vekildeki zarar sayıları bir üst sınama, tahmin değil.
- **Kimlik adaylarının sayıları benzetimdir.** `synthetic_bed/` altındaki her sayı uydurma bir
  üretici modelden gelir; gerçek gömmeler hakkında kanıt değildir ve tutma kararında sayılmaz.
- **Süreler tahmindir.** Günün sırasındaki "yaklaşık 85 ve 44 dakika" depodaki çağrı başına
  sürelerden hesaplandı; diğer adımların süresi bilinmiyor.
- **Geliştirme verisinde seçilen nokta sonuç değildir.** `dev_measure.py` noktayı, raporladığı
  veride seçer; tutulan bir adayın çalışma noktası kayıtlı kalibrasyon bölmesinde yeniden
  seçilir.
- **Yöntem yeni sette "çalışıyor" denmez.** Yeniden yazılmış metinde ölçüm yok; denetimin
  gösterdiği başarısızlıklar (farklı sözlü çiftler, kişi değerli ilişkiler, benzer kayıtların
  NLI'dan geçmesi) hâlâ ölçülmeyi bekliyor.

## 12. 30 Kasım: gönderim, oturumun özeti, başka bilgisayarda devam

**Ne gönderildi.** `claude/hnav-presentation-evidence` dalı 30 Kasım'da gönderildi. 24 Kasım
15:51'e kadarki on commit olduğu gibi duruyor (karar tablosu, `strict_conflict` kuralı, ölçüt
v2, doğrulama örnekleminin çekilmesi, test seti tasarımının ilk hâli). Ondan sonraki işler,
son durumdan alana göre ayrılmış birkaç commit olarak gönderildi; bu commit'lerin tarihi
30 Kasım'dır, işlerin tarihi değil. 25 Kasım 02:30'dan 30 Kasım'a kadar depoda başka iş
yapılmadı; GPU günü henüz olmadı.

**Bu oturumun özeti (24 Kasım öğleden sonra – 25 Kasım'ın ilk saatleri).**

1. *Etiketler.* `strict_conflict` kuralı kararlaştırıldı ve kodla uygulandı (2.637 çift
   kimliğinin 746'sı). Ölçüt v2 sabitlendi; "emin değilim" yanıtı eklendi. Kimin hangi sayfayı
   doldurduğu düzeltildi. İlk doğrulama sayfası iki yazarın yanıtlarıyla puanlandı
   (`update_conflict` κ 0,987; `strict_conflict` κ 0,964); dosyalar yalnız yanıtları taşır,
   okuma süresi kaydı yoktur (`PROTOCOL_ANNOTATION.md` §6, madde 12). İkinci sayfa (150 yeni
   çift) çekildi, kullanılmadı. Ortak yazarın ölçüt ve karar tablosu onayı bekleniyor.
2. *Protokol kararları (birinci yazar, 25 Kasım).* Yeniden yazan model Sonnet 5.5 (effort
   high); barındırılan yanıtlayıcı Opus 5.5 (effort medium); ikinci kodlayıcı bge-m3;
   kişi değerli ilişkilerin payı azaltılır; eşik deponun kendi dağılımından gelir; yöntem
   kayıttan önce geliştirilir.
3. *Tasarım denetimi.* Yöntem olduğu hâliyle yeni sette üç yerde bozulur: anahtar silinmesi,
   farklı yazılmış çiftlerin görülmemesi, kişi değerli ilişkilerde düşük benzerlik. Ayrıca
   hatanın uydurma öznelerde hiç görünmeme riski var (H1). Hepsi
   `PROTOCOL_GENERALISATION_ADDITIONS.md`'de, öneri olarak.
4. *Geliştirme aşaması (gece).* Silme kuralları, depoya göreli benzerlik, yalıtım korumaları,
   kimlik adayları, ayrıştırıcısız yeniden uydurma, üreticide geliştirme bölmesi ve yeni
   ilişki tablosu, üretilen deponun benchmark hattından geçirilmesi, katı puan, GPU günü
   ölçüm betiği ve iki çalışma kılavuzu. Sayılar ve dosyalar Bölüm 11'de ve
   `YAPILANLAR.md`'de. Gecenin sayıları sh_6k ve sh_32k'da, kalıp cümlelerde, ham kosinüsle ve
   en kötü durum doğrulama varsayımıyla alındı: yön gösterir, gerçek taramanın sonucu değildir.
   Yeniden yazılmış metinde hiçbir şey ölçülmedi.
5. *Makale taslağı.* `hnav_geo_draft.tex` satır 128 düzeltildi (sh_6k yerel doğrulukları yanlış
   modellerin karşısındaydı).

**Sıradaki iş.** GPU günü: `pipelines/DEV_DAY_RUNBOOK.md`, sırasıyla. İlk adımı yeniden yazım
(birinci yazar, düz terminal; `stage0_results/genset_dev/README.md`), ilk ölçümü iki yerel
modelin uydurma öznelerdeki doğruluğu. Bekleyen kararlar: Bölüm 11'deki liste ve
`WEEKLY_PLAN.md` Bölüm 8.

**Depoyla gelmeyenler (başka bilgisayarda yok).**

- Oturumun sohbeti ve Claude'un yerel hafızası. Bu not ve işaret ettiği dosyalar yeterlidir.
- Oturumun geçici klasörü silindi. Orada duran iki şey yeniden üretilemez ama gerekirse
  yeniden yazılabilir: gece ajanlarına verilen görev tanımları, ve "hata uydurma öznelerde
  görünmezse" çalışmasının sayım betiği (`PROTOCOL_GENERALISATION_ADDITIONS.md`'nin o
  bölümündeki sayılar depodaki sonuç dosyalarından sayılmıştı; betiği depoda değil).
- `uv` paket önbelleği. Testlerin çalışan biçimi ilk seferde paketleri indirir (ağ gerekir):
  `uv run --no-project --with pytest --with numpy --with scikit-learn --with nltk --with tiktoken python -m pytest -p no:cacheprovider hnav/tests/ -q`.
  `makine-koruma` sarmalayıcısı (`heavy pytest -- …`) yalnız ikinci bilgisayara özgüdür; başka
  makinede komut onsuz çalışır.
- Gömme önbelleği (`hnav/_cache/emb/`) ve olgu vektörleri yalnız GPU makinesinde.
- `.env` dosyası ve model sunucusu ayarları (GPU makinesi).

**Başka bilgisayarda ilk adımlar.** `git fetch` ve `git checkout claude/hnav-presentation-evidence`
(dal yeniden yazılmadı; düz `git pull` yeter). Testleri bir kez koş. Sonra bu bölüm →
Bölüm 11 → `WEEKLY_PLAN.md` Bölüm 0 ve 8. Commit kimliği ve push kuralı Bölüm 9'daki gibi:
`-c user.name="Ege" -c user.email="69218899+kutluege@users.noreply.github.com"`; push yalnız
yazar o an isterse.

## 13. 30 Kasım akşamı: dizüstünde yapılanlar, kalınan yer

**Yapılanlar** (ayrıntı `YAPILANLAR.md`, 30 Kasım):

- Salı (24 Kasım) sonrası GitHub'dan çekildi (`e034600`'a kadar).
- `strict_conflict` karar tablosu hoca için İngilizce, örnekli bir belge olarak yazıldı
  (claude.ai'de, depoda değil). Ortak yazarın onayı bekleniyor.
- Yeniden yazım istemcisi Windows'ta çalışır hale getirildi; üreticinin girdileri her
  bilgisayarda LF (`.gitattributes`).
- GPU gününün 2. ve 3. adımı dizüstünde bitti: `dev1`, `dev2` ve iki ikiz dosyası Sonnet 5.5
  (effort high) ile yeniden yazıldı ve birleştirildi; parça bütçesi doğrulandı.

**Commit'ler yereldir, gönderilmedi** (`f9f2675` … son commit). GPU makinesinin bunlara
ihtiyacı var: devam etmeden önce yazar push'a karar verir (push, yeniden yazılmış geliştirme
depolarını herkese açık yapar; kayıtlı test seti ya da sonuç içermez) ya da
`stage0_results/genset_dev/` elle taşınır.

**Kalınan yer:** `pipelines/DEV_DAY_RUNBOOK.md`, 4. adımdan itibaren (GPU). Önce
`YAPILANLAR.md`'deki iki not okunur: parça sınırında sıra numarası ayrılan kayıtlar (açık
madde 6) ve bazı ilişkilerde az kalıp.

**Yazarı bekleyenler (bu oturumda konuşuldu, karar verilmedi):**

1. Karar tablosu belgesinin hocaya gönderilmesi ve onayı.
2. `[MODEL]` = Qwen3-4B (üretici karşılaştırıcı) ve `[MARGIN]` = 5 puan: öneri, onay
   bekliyor.
3. Geliştirme aşamasına bitiş tarihi: öneri en geç 9 Aralık; yoksa yöntem olduğu hâliyle
   kaydedilir.
4. GPU makinesi: kendi GPU makinesi mi, BSC mi.
