# Yapılanlar

*Natural Language Processing* (Cambridge) başvurusu için tamamlanan işlerin tarihli kaydı.
Buraya yalnızca bitmiş ve kontrol edilmiş iş yazılır; planlanan ve süren işler
`WEEKLY_PLAN_NOTES.md` dosyasındadır. Her maddede işin nerede durduğu (dosya, commit) yazar.

## 2026-11-21

- **Genelleme protokolü depoya alındı.** `paper/PROTOCOL_GENERALISATION.md`, taslak v0.1,
  kayıt edilmedi (commit `f757817`).
- **Dergi hazırlık planı ve çalışma kuralları.** `paper/journal/READINESS_PLAN.md` ve bundan
  yazılan `paper/journal/SKILL.md` (`.claude/skills/nlp-journal/` üzerinden yüklenir)
  (commit `8c507e2`).

## 2026-11-22

- **Başvuru kaynağı depoya alındı.** `tezim_paper@1e39c8d` deposundan yalnızca Cambridge
  sürümü: `paper/nlp_cambridge/` (`main_nlp.tex`, sınıf dosyası, kaynakça, şekiller, derlenmiş
  PDF). Düzenlenecek tek dosya `main_nlp.tex` (commit `d044265`).
- **Hafta planı için notlar.** `paper/journal/WEEKLY_PLAN_NOTES.md`: açık kararlar ve iş
  kalemleri (commit `d044265`).
- **İnsan incelemesi pilotu hazırlandı.** Ayrıştırıcı ile GPT-5-mini hakeminin ayrıştığı
  katmanlardan 50 çift ve 10 kontrol çifti, kör etiketleme sayfası (Türkçe arayüz, İngilizce
  kayıt) ve puanlayıcı: `hnav/labeling/audit_human_pilot.py`,
  `stage0_results/conflict_pairs/human_pilot/` (commit `370e271`, `a06f47b`).
- **Model etiketleyici hattı kuruldu.** `hnav/labeling/audit_model_annotator.py` (insan
  etiketlerini kalibrasyon ve ayrı tutulan kısım olarak böler, kör partileri üretir, etiket
  dosyalarını doğrular ve puanlar, partileri paralel işçilere dağıtır), 10 test, alt ajan
  tanımı `.claude/agents/pair-annotator.md` (Claude Fable 5.2, effort medium; yalnızca dosya
  okur ve yazar, kod çalıştıramaz). Geçme ölçütü etiketlemeden önce sabitlendi: ayrı tutulan
  20 çiftte insanla uyum `update_conflict` için en az 0,85, diğer beş alanın her biri için en
  az 0,80.
  1. aşama için 5.397 çiftlik 54 kör parti üretildi
  (`stage0_results/conflict_pairs/model_annotation/batches/stage1/`): dengeli değerlendirme
  kümesi ile `rejected` ve `discovered_unverified` katmanları, pilot çiftleri hariç.
  (commit `1ece964`, `61295b6`).
- **İnsan etiketlemesi 60 çifte yapıldı.** Tek etiketleyici (Ege Kutlu), kör, altı alan
  *[Düzeltme, 24 Kasım: bu sayfayı Ege Kutlu değil, ortak yazar Şener Özönder doldurdu; bkz.
  24 Kasım girişi]*;
  Türkçe arayüz, İngilizce kayıt. Tartışmalı 50 çiftin 38'inde `update_conflict` ayrıştırıcıyla,
  12'sinde GPT-5-mini hakemiyle aynı yönde; 10 kontrol çiftinin 10'unda ikisiyle de aynı.
  Hakemle en çok ayrışılan alan `values_incompatible` (60'ta 27 uyum). Dosyalar:
  `stage0_results/conflict_pairs/human_pilot/pilot_sheet.filled.csv`, `PILOT_SUMMARY.md`.
  Alınan dosyada her satır fazladan bir tırnak katmanına sarılıydı (bir tablo programında
  yeniden kaydedilmiş); katman kaldırıldı, cümleler boş formla birebir doğrulandı, alınan hâli
  `pilot_sheet.filled.as_saved.csv` olarak duruyor (commit `c6cf01b`).
- **Claude Fable 5.2 insan seçimlerine göre kalibre edildi ve yönerge bir skill dosyasına
  kaydedildi.** `.claude/skills/pair-labelling/SKILL.md`: insanın kararlarından çıkarılan
  kurallar ve 60 çiftin tamamı örnek olarak. "Kalibre" burada yönerge ve örnekle yönlendirme
  demektir; modelin ağırlıkları değişmedi, ince ayar yapılmadı. Her kural "insan etiketinde
  gözlendi" ya da "yazılı ölçütten çıkarıldı" diye işaretli; `strict_conflict` tablosundaki 37
  ilişkiden 15'i gözleme, 22'si çıkarıma dayanıyor.
- **Ayrı tutulan 20 çiftte kör sınama geçti.** Yönerge önce 60 çiftin 40'ından yazıldı ve
  sınamadan önce commit edildi (`c6cf01b`); bir alt ajan (Fable 5.2, effort medium) kalan 20
  çifti insan etiketini görmeden etiketledi. İnsanla uyum: `update_conflict` 20/20, altı alanın
  tamamı 19/20 (tek fark `strict_conflict`, P059). Önceden sabitlenen ölçüt (0,85 ve 0,80)
  geçildi. Örnek küçük: 20/20 için Wilson %95 alt sınırı 0,84. Sınamadan sonra yönergeye 20
  çift örnek olarak eklendi ve `strict` tablosunda bir satır değişti (commit `1920811`); bu son
  sürüm görülmemiş insan etiketiyle ayrıca sınanmadı.
- **Alt ajanlar 1. aşamadaki bütün çiftleri bu yönergeyle etiketledi.** Arka planda paralel
  çalışan 9 alt ajan (Fable 5.2, effort medium), her biri 6 parti, toplam 5.397 çift; 54 etiket
  dosyasının hepsi geçerli (commit `0699a61`). Her ajan bir partiyi (100 çift) okuyup 100
  satırını tek adımda yazdı; ajan başına süre 159–172 saniye. Ajanlar genel amaçlı tipteydi
  (kısıtlı `pair-annotator` tipi oturumda yüklenmedi); "kod çalıştırma, başka dosya açma"
  kuralı talimata ve ajanların kendi raporuna dayanıyor. Sonuç
  (`stage0_results/conflict_pairs/model_annotation/MODEL_ANNOTATION_SUMMARY.md`; sayılar ayrı
  tutulan 20 çifti de içerir):

  | Katman | Etiketlenen | Model `update_conflict` = evet | Ayrıştırıcıyla uyum | Hakemle uyum |
  |---|---|---|---|---|
  | core | 2.385 | 2.383 | 0,999 | 0,999 |
  | update_only_fork | 259 | 229 | 0,884 | 0,116 |
  | rejected | 11 | 11 | 1,000 | 0,000 |
  | discovered_unverified | 96 | 14 | 0,854 | 0,146 |
  | negative (değerlendirme kümesi) | 2.666 | 0 | 1,000 | 1,000 |

  Tutarlılık: aynı cümle çifti farklı alt kümelerde farklı kimlikle yer aldığı için 1.164 çift
  farklı partilerde birden çok kez etiketlendi; altı etiketin tamamı 1.164'ünde aynı. İki cümlenin
  de ayrıştığı 5.400 çiftte `same_referent` her zaman "özne dizgesi aynı" ile, `same_relation`
  5.394'ünde "şablon aynı" ile örtüşüyor. Yani model etiketi, insanın kuralının ölçekli
  uygulamasıdır; ayrıştırıcıdan ayrıldığı yer kapsama ve eş ad durumlarıdır (aynı şablon, farklı
  değer olan 3.473 çiftin 55'i uyumlu sayıldı).
  Sınırlar: bunlar model etiketidir, insan etiketi değildir; altın veri seti değişmedi.
  `strict_conflict` hakemin `gold_strict` etiketiyle core katmanında yalnızca 0,496 uyumlu,
  çünkü insan "tek değerli" ilişkiyi dar tanımlıyor ve tablonun çoğu çıkarım.
- **Alt ajanlar kalan bütün çiftleri de etiketledi (2. aşama).** Değerlendirme kümesi dışındaki
  49.112 negatif çift, 492 parti, 82 paralel alt ajan (Fable 5.2, effort medium; iş akışıyla, aynı
  anda en çok 16), aynı yönerge. 492 etiket dosyasının hepsi geçerli. Süre yaklaşık 22 dakika,
  yaklaşık 9 milyon alt ajan token'ı. 49.112 çiftin hepsinde `update_conflict` = hayır; hakem ve
  ayrıştırıcıyla tam uyum.
  Partiler tek katmandan olduğu için her partiye, 1. aşamada etiketlenmiş çiftlerden 10 tanesi yeni
  kimlikle ve rastgele sırayla karıştırıldı (toplam 4.920 kontrol satırı; ajan bunları ayırt
  edemez). 4.920'sinin hepsi altı alanda da 1. aşamadaki etiketin aynısını aldı.
- **Sonuç: altın veri setindeki 54.569 çiftin hepsinin bu açıdan bir etiketi var.** 60 çift insan
  (20'si ayrıca model), 54.509 çift yalnızca model. Birleşik dosya:
  `stage0_results/conflict_pairs/model_annotation/MODEL_LABELS.csv` (54.529 model satırı), özet
  `MODEL_ANNOTATION_SUMMARY.md`, çalıştırma kaydı `RUN_LOG.json`.
  - Tutarlılık (bütün tur): 54.529 satır 47.052 ayrı cümle çifti. Farklı partilerde birden çok kez
    etiketlenen 7.092 cümle çiftinin 7.091'i altı alanda aynı. Tek fark bir alandaki tek bir
    hata (`b24776`, `same_referent`; `update_conflict` etkilenmiyor), `RUN_LOG.json`'da kayıtlı,
    etiket dosyası düzeltilmedi.
  - Model `update_conflict` = evet: 2.637 çift, tamamı 1. aşama katmanlarında.
  - Yazılı ölçütün türetme kurallarından sapan satır yok (`update_conflict` dört denetimin
    kesişimi; `strict_conflict` yalnızca `update_conflict` evet iken).
  - Altın veri seti ve makaledeki sayılar değişmedi. Bu etiketler model etiketidir; insan
    kanıtı 60 çifttir ve modelin insanı izlediğine dair bağımsız kanıt ayrı tutulan 20 çifttir.

## 2026-11-23

- **Altın ile model etiketinin ayrıştığı çiftler için kör inceleme sayfası hazırlandı.**
  `hnav/labeling/audit_disagreement_review.py` (`build`, `score`), 8 test; dosyalar
  `stage0_results/conflict_pairs/disagreement_review/` (`disagreement_label.html`,
  `disagreement_sheet.csv`, `disagreement_README.md`, `disagreement_key.json`). Sayfa pilotla aynı
  araç ve aynı altı alan; hangi kaynağın ne dediğini göstermez. Henüz doldurulmadı.
  - `update_conflict` için altın (`gold_update`) ile model 57 çiftte ayrışıyor: fork 30, core 2
    (ikisi de altın evet, model hayır; 32'si değerlendirme kümesinde), rejected 11,
    discovered_unverified 14 (altın hayır, model evet).
  - Bu 57 çift 40 ayrı cümle çifti: aynı cümleler farklı alt kümelerde ayrı kimlikle geçiyor. Sayfa
    her cümle çiftini bir kez gösterir (40 satır); yanıt o metni taşıyan bütün kimliklere uygulanır.
  - 40 cümle çiftinin 10'u (57 kimliğin 16'sı) pilotta zaten etiketlenmişti ve yönergede modele
    örnek olarak gösterildi; bu 16'sında insan etiketi modelle aynı, yani orada model insan etiketini
    yineliyor. İnsan için yeni olan 30 cümle çifti (41 kimlik, 22'si değerlendirme kümesinde).
  - 5 cümle çifti farklı alt kümelerde zıt altın etiket taşıyor (4'ü bir yerde core, başka yerde
    rejected; 1'i fork ve rejected): hakem aynı metne çağrıdan çağrıya farklı karar vermiş.
  - Sınır: sayfa yalnızca ayrışan çiftleri içerir; altın ile modelin uyuştuğu çiftler hakkında bir
    şey söylemez. Model pilot etiketleyicinin okumasına göre kalibre edildiği için, incelemeyi aynı
    kişi yaparsa sonuç modelden bağımsız olmaz.
- **Ayrışma sayfası dolduruldu ve puanlandı.** Tek etiketleyici, 40 cümle çifti, boş hücre yok,
  yazılı ölçütün türetme kurallarından sapan satır yok. Dosyalar:
  `stage0_results/conflict_pairs/disagreement_review/disagreement_sheet.filled.csv`,
  `DISAGREEMENT_SUMMARY.md`.
  - `update_conflict`: 40 cümle çiftinin 39'unda (57 kimliğin 56'sında) insan modelle aynı yönde,
    1'inde altınla. Pilotta görülmemiş 30 cümle çiftinde 29 (41 kimliğin 40'ı). Tek istisna D005
    (country music / bluegrass music): model alt tür sayıp "uyumlu" dedi, insan "uyumsuz" dedi.
  - Katmana göre (kimlik): fork 30'da 29, core 2'de 2, rejected 11'de 11, discovered_unverified
    14'te 14 modelden yana.
  - Zıt altın etiket taşıyan 5 cümle çiftinin 5'ine insan "çatışma" dedi.
  - Pilotta etiketlenmiş 10 metinde insan `update_conflict` için kendi pilot etiketiyle 10/10 aynı.
  - `strict_conflict` kararsız: pilottaki P059 ile aynı metinde (D002) insan bu kez "evet" dedi
    (pilotta "hayır"), dil ilişkili üç yeni satırda da "evet" (D003, D007, D014) ve vatandaşlıkta
    bir "evet" (D006). Model bu beşinde "hayır" diyor; yönergedeki tabloda "original language of"
    satırı P059'dan sonra "tek değerli değil"e çevrilmişti. Yeni 30 metinde `strict_conflict` uyumu
    26/30.
  - İnsan etiketi olan her metinde insan, kalanında altın (= model) alınırsa çıkan birleşik
    `update_conflict` seti modelden 1 çiftte, mevcut `gold_update`'ten 65 çiftte ayrılıyor: fork 34 ve
    core 2 "çatışma değil"e (36'sı değerlendirme kümesinde), rejected 12 ve discovered_unverified 17
    "çatışma"ya. Bu set dosyaya yazılmadı; altın veri seti değişmedi.
- **`strict_conflict` kuralı yeniden tanımlandı (etiketleyicinin kararı).** İlk ölçüt bu alanı iki
  ayrı biçimde tanımlıyordu ("iki cümle aynı anda doğru olamaz" ve "ilişki tek değerliyse") ve
  ikisi, ilişki çok değerli olduğu halde iki değerin birbirini dışladığı çiftlerde ayrışıyordu
  (D006: ABD ve antik Roma vatandaşlığı; D024: Lu ve New York'ta çalışmak). Model yönergesi
  yalnızca ikinci okumayı uyguluyordu. Yeni kural: `update_conflict` evet ise ve iki cümle o varlık
  için aynı anda doğru olamıyorsa `strict_conflict` evet; ilişki tablosu kural değil, örnek.
- **`strict_conflict` için tek soruluk referans sayfası hazırlandı.**
  `hnav/labeling/audit_strict_review.py` (`build`, `score`), 5 test; dosyalar
  `stage0_results/conflict_pairs/strict_review/`. 103 cümle çifti: daha önce insanın
  `update_conflict` evet dediği 53 metin (eski yanıtlar belirsiz ölçütle verilmişti) ve hiç
  görülmemiş 50 metin (37 ilişkinin her birinden en az bir). Henüz doldurulmadı. Mevcut model
  etiketleri ve altın veri seti değişmedi.
- **`strict_conflict` referans sayfası geldi, puanlandı ve bağımsız olarak denetlendi; henüz
  referans olarak kullanılmıyor.** Dosyalar: `strict_review/strict_sheet.filled.csv` (alındığı
  hâliyle), `STRICT_REVIEW_SUMMARY.md`. Denetimi ayrı bir alt ajan (Claude Opus 5.5, effort high)
  yaptı; sayılar onun çalıştırdığı betiklerden ve depodaki puanlayıcıdan.
  - 103 satırın 18'i "evet". Yanıt yalnızca ilişki şablonuna bağlı: sayfadaki 42 şablonun hiçbirinde
    iki yanıt birden yok; değer çiftine göre karar verilen tek satır yok.
  - Sayfa, aynı gün kayda geçen kararla ((a) tek değerli ilişki ya da (b) birbirini dışlayan
    değerler) uyuşmuyor: kararı doğuran iki çiftin ikisi de "hayır" (D006 → S045, D024 → S032) ve
    (b) hiçbir satırda uygulanmamış. Yönergenin açıkça "tek değerli" saydığı iki durumda da "hayır":
    başkent (S033, S062) ve hükümet başkanı eş ifadesi (S064, S068, S095).
  - Önceki yanıtlarla: 53 metnin 43'ü aynı, 10'u değişmiş, hepsi evet → hayır; 9'u aynı gece
    doldurulan ayrışma sayfasındaki yanıtı tersine çeviriyor.
  - İç tutarlılık: "birden fazlası düşünülebilir" gerekçesi CEO, başkan ve baş antrenörde "evet",
    başkent, genel merkez, evlilik, kıta ve yönetmende "hayır" veriyor.
  - Kaynak: 103 satırın 91'inde not var, ilk 12 satırda yok. Notların hepsi İngilizce, 28 ayrı
    metinden oluşuyor ve ilk 12 satıra atıf yapıyor ("consistent with S009"); "conservative rule"
    gibi yönergede olmayan terimler içeriyor. Sayfanın üretimi ile dosyanın kaydı arasında 815
    saniye var. Önceki iki sayfada hiç not yoktu. Bunlar notların toplu üretilmiş ya da
    yapıştırılmış olmasıyla uyumlu; kimin ya da neyin yazdığını göstermez. Etiketleyiciye soruldu.
  - **Etiketleyicinin yanıtı (23 Kasım):** S012'den sonraki satırları bir modele doldurtmuş. Buna
    göre bu sayfada insan etiketi yalnızca ilk 12 satırdır (S000–S011); S012–S102 (91 satır) model
    çıktısıdır, hangi model olduğu kayıtlı değil. Bu 91 satır insan referansı olarak kullanılmaz ve
    hiçbir yerde insan etiketi diye sayılmaz. Dosya alındığı hâliyle duruyor.
  - Sonuç: sayfadaki tablo kural sayılırsa `strict_conflict` şablondan türetilir, model koşusu
    gerekmez; mevcut model etiketlerinden 360 çift kimliği (222 cümle çifti) evet → hayır olur
    (evli 91, kıta 71, genel merkez 70, başkent 67, yayıncı 29, yönetmen 26, eş ifade 5, dil 1) ve
    "evet" 776'dan 416'ya iner. Kayıtlı karar geçerliyse sayfanın 7 satırı kararla çelişiyor, 3
    satırı sınırda, altı ilişkinin tek değerli olup olmadığı açık; (b) için yaklaşık 708 cümle
    çiftinde çift düzeyinde karar gerekir ve sayfada (b) örneği hiç yok. Hiçbir koşu yapılmadı;
    model etiketleri ve altın veri seti değişmedi.
- **Model etiketleyici turu için ek kayıt.** Etiketleyen alt ajanlar bu depoda çalıştı; ortam
  belgelerine göre bu tür alt ajanlara deponun `CLAUDE.md` dosyası veriliyor. Orada çift düzeyinde
  etiket yok, ama katmanların ve etiket kurallarının tanımı var. Koşu sırasında denetlenmedi;
  `model_annotation/RUN_LOG.json` içine `context_caveat` olarak yazıldı.
- **Yedi haftalık plan yeniden yazıldı.** `paper/journal/WEEKLY_PLAN.md`: yazarın 21 Kasım planı,
  bu iki günün bulgularına ve 23 Kasım'da verilen kararlara göre güncellendi. Gönderim 14 Ocak
  2027. Beş iddia (C1–C5), her birinin elde olan ve eksik kanıtı, 0–7. haftaların iş listesi.
  Kararlar: LLM karşılaştırması hem uçtan uca hem çift düzeyinde; "küçük model, filtreyle büyük
  model kadar" iddiası için Claude Haiku 5.5 aynı düzenekte koşulacak; veri FactConsolidation
  görevine iki ek olarak sunulacak; iki insan etiketleyici yazarların kendisi, yaklaşık 200 cümle
  çifti. Aynı gün iki ek: büyük model koşusu API yerine yazarın Claude Code aboneliğiyle, depo
  dışında boş bir klasörden tek seferlik komut satırı çağrılarıyla yapılacak (hangi model: Sonnet
  5.5 ve ikinci nokta olarak Haiku 5.5 önerildi, yazarın onayı bekleniyor); `strict_conflict`
  işi, referans sayfasıyla ilgili iki soru yanıtlanana kadar bekliyor.
- **Etiketleme protokolü yazıldı (taslak v0.1, kayıtlı değil).** `paper/PROTOCOL_ANNOTATION.md`.
  Yedi aşama: kurallar (ölçüt v2 ve karar tablosu), insan tohumu (60 çift), kalibrasyon ve ayrı
  tutulan sınama, modelle ölçekleme, ayrışmaların insan incelemesi, iki etiketleyiciyle bağımsız
  denetim, derleme. 1–4. aşamalar 22–23 Kasım'da yapıldığı için protokol onlar için plan değil
  kayıttır ve öyle yazıldı; 0, 5 ve 6. aşamalar başlamadan sabitleniyor. Sapmalar bölümünde:
  önceden kayıt olmaması, ölçüt v1'in belirsizlikleri, tek etiketleyici, etiketleyicilerin yazar
  olması, model işçilerinin körlüğünün talimata dayanması, 91 satırı modelle doldurulan
  `strict_conflict` sayfasının dışarıda bırakılması. Etiketleyici, 60 çiftlik pilot sayfasını ve 40
  çiftlik ayrışma sayfasını kendisinin doldurduğunu bildirdi (23 Kasım); protokolün §6.7'sine
  böyle yazıldı *[Düzeltme, 24 Kasım: beyan düzeltildi; pilotu ortak yazar, ayrışma sayfasını
  birinci yazar doldurdu]*. Bu iki sayfada çift başına süre kaydı yok, dayanak etiketleyicinin beyanı.
- **`strict_conflict` karar tablosu hazırlandı (protokolün 0. aşaması; doldurulmayı bekliyor).**
  `hnav/labeling/strict_decision_table.py`, 3 test; `strict_review/DECISION_TABLE.md` (okumak
  için) ve `decision_table.csv` (doldurmak için). Altı kural kararı (D1–D6) ve 40 ilişki, onları
  tek değerli yapacak gerekçeye göre dört grupta: tanım gereği tek (6 ilişki, 283 çift kimliği),
  bir anda tek sahibi olan (12 ilişki, 494), birden çok değer olağan (20 ilişki, 1.851), aynı
  ilişkinin iki ifadesi (2, 9). Toplam 2.637 çift kimliği, 1.692 cümle çifti. Her ilişkinin
  yanında ilk yönergedeki model yanıtı ve birinci yazarın kendi önceki yanıtları var *[Düzeltme,
  24 Kasım: `P` ile başlayan yanıtlar ortak yazarın, `D` ile başlayanlar birinci yazarın]*. Gruplama,
  23 Kasım denetiminde görülen tutarsızlığı (aynı gerekçeye iki ayrı yanıt) önlemek için.
- **Ölçütün ikinci sürümü taslak olarak yazıldı.** `paper/RUBRIC_V2.md`. İlk ölçütün açık bıraktığı
  beş noktayı kapatıyor; dört seçim ([R1]–[R4]) ve `strict_conflict` paragrafı yazarların onayını
  ve karar tablosunu bekliyor. Örnekler uydurma, veri setinden değil.
- **Genelleme protokolüne eklenecek metin yazıldı.** `paper/PROTOCOL_GENERALISATION_ADDITIONS.md`:
  iki baseline, üretici karşılaştırıcı, maliyet, barındırılan referans model ve onun için önceden
  sabitlenen ifade kuralı, çift düzeyinde okuyucu karşılaştırması, etiket duyarlılığı. Protokolün
  v0.1 metnine dokunulmadı; beş değer kayıtta sabitlenecek.
- **5. aşamanın aracı yazıldı; örneklem henüz çekilmedi.** `hnav/labeling/audit_validation.py`, 6
  test. Örneklemi çeker, her çifte harcanan süreyi ve tamamlanma anını kaydeden iki soruluk sayfayı
  üretir, iki etiketleyiciyi puanlar (κ, her kaynağa karşı uyum, uyuşan katmanlarda hata üst
  sınırı, süre özeti). Gerçek veride kuru koşu: 150 cümle çifti (40 tartışmalı, 40 core, 40 benzer
  negatif, 15 update-only, 15 karantina); uygun havuzlar sırasıyla 1.497, 132, 113 ve 59. Sayfanın
  süre kodu sahte bir tarayıcı ortamında denendi: iki çiftte 7 ve 4 saniye, sekmenin gizli kaldığı
  100 saniye sayılmadı. Araç, taslak hâldeki bir ölçütle sayfa üretmeyi reddediyor; örneklem
  protokol kaydından sonra çekilecek.

## 2026-11-24

- **Devir notu yazıldı ve dal GitHub'a gönderildi.** `paper/journal/DEVIR_NOTU.md`: kararlar,
  yapılanlar, yapılacaklar, açık kararlar, çalışma kuralları ve depoyla birlikte gelmeyenler; iş
  başka bir bilgisayardan sürdürülecek. `CLAUDE.md`'ye bu nota yönlendiren bir bölüm eklendi.
  Yalnızca ilk bilgisayarın geçici klasöründe duran betikler depoya alındı:
  `strict_review/audit_scripts/` (23 Kasım denetiminin betikleri) ve
  `conflict_pairs/nli_preliminary/` (NLI ön ölçümünün seçim ve koşu betikleri, özet tablo; seçim
  betiğinin ilk koşudaki 2.135 çifti aynen ürettiği doğrulandı). NLI'ın çift başına skorları
  bilerek depoya alınmadı.
- **Kimin hangi sayfayı doldurduğu düzeltildi (birinci yazarın beyanı, 24 Kasım).** 60 çiftlik
  pilot sayfasını ortak yazar Şener Özönder doldurdu (birinci yazarın bilgisayarında); 40 cümle
  çiftlik ayrışma sayfasını birinci yazar Ege Kutlu doldurdu. 23 Kasım'da kayda "ikisini de
  birinci yazar doldurdu" diye geçmişti. Sonuçları: model ortak yazarın etiketlerine göre
  kalibre edildi, dolayısıyla modelle uyumu bağımsız kanıt olmayan etiketleyici ortak yazar;
  ayrışma incelemesindeki 57'de 56 sonucu ise pilotu etiketlememiş kişiden geliyor.
  `strict_conflict` sayfasının ilk 12 satırını kimin doldurduğu henüz teyit edilmedi.
  Düzeltilen dosyalar: `paper/PROTOCOL_ANNOTATION.md` (v0.2; §3, §4, §5, §6.3, §6.7),
  `paper/RUBRIC_V2.md`, `strict_review/DECISION_TABLE.md`, `DEVIR_NOTU.md` ve bu kayıttaki eski
  girişlere düzeltme notu.
- **`strict_conflict` kuralı kararlaştırıldı (birinci yazar; ortak yazarın imzası bekliyor).**
  Tanım: iki cümlenin birbirini dışlaması. Tek başına doğru olamayacak bir cümle katı çatışma
  yaratmaz (David Crane, ABD / antik Roma; Konfüçyüs, Lu / New York). Bu, 23 Kasım kararının
  yerini alıyor. Karar tablosu dolduruldu: D1 evet, D2 evet, D3 onay, D4 hayır; "özgün dil" ve
  "ilk yayıncı" hayır. `strict_decision_table.py apply` ile uygulandı (model koşusu yok):
  2.637 çift kimliğinin 746'sı (yüzde 28,3), 1.692 cümle çiftinin 441'i (yüzde 26,1) katı
  çatışma; A grubu 247/283, B grubu 494/494, C grubu 0/1.851. Modelin 3. aşamadaki etiketinden
  30 çift kimliği ayrılıyor (29'u ilk yayıncı). Dosyalar: `strict_review/decision_table.csv`,
  `strict_by_rule_labels.csv`, `STRICT_BY_RULE_SUMMARY.md`.
- **Ölçüt v2 sabitlendi (birinci yazar; ortak yazarın onayı bekliyor).** Dört seçim: (1)
  "written in the language of" ile "The original language of" aynı özellik; sınama "iki ifade
  zorunlu olarak aynı şeyi söylüyorsa"; (2) "President of" için sabit eşleme yok; (3) kapsama
  parçası, türü, kolu ya da mezhebi; veri setinden hiçbir çift için hüküm yok; (4) kapsama ya
  da iki ifadenin aynı özellik olup olmadığı bilinmiyorsa üçüncü yanıt "emin değilim", o çift
  insan etiketi almaz. Etiketleyiciye gösterilen metin ayrı dosyalarda:
  `paper/RUBRIC_V2_ANNOTATOR_EN.txt` ve Türkçe çevirisi `..._TR.txt` (yalnızca yönerge ve
  uydurma örnekler; `RUBRIC_V2.md` veri setinden çiftleri ve eski yanıtları andığı için
  etiketleyiciye gösterilmiyor).
- **Etiketleme araçları güncellendi (alt ajan, dört commit).** `strict_decision_table.py`:
  `apply` adımı; eksik ya da çelişkili tabloyu reddediyor; `build` dolu tabloyu `--force`
  olmadan boşaltmıyor. `audit_validation.py`: üçüncü yanıt `unsure` (κ ve bütün oranlar yalnız
  evet/hayır yanıtları üzerinden, kullanılan ve dışarıda kalan çift sayısıyla); test seti
  çiftleri ayrı sayfa (`build-test-set`, kimlikler `T000…`), ana sayfa test seti sayfasından
  bağımsız; `--extra` kaldırıldı. Altı test dosyasında 44 testten 78'e; sızıntı ve içe aktarma
  testleriyle birlikte 86 geçti.
- **5. aşamanın ana sayfası üretildi; henüz yanıt yok.** `stage0_results/conflict_pairs/
  validation/`: 150 cümle çifti (40 tartışmalı, 40 core, 40 benzer negatif, 15 update-only, 15
  karantina), tohum 20261126, derleme kimliği `841a11d328c139db`. Plan örneklemin protokol
  kaydından sonra çekilmesini söylüyordu; birinci yazarın isteğiyle 24 Kasım'da, kayıttan önce
  çekildi (protokol §6.9). Örneklem bileşimi 23 Kasım'da commit edilen tasarımla aynı.
- **Model etiketleyici yeniden koşulmadı.** Fable 5.2 54.569 çiftin 54.529'unu etiketledi;
  kalan 40'ı yönergesinin örnekleri. Yönergesi `update_conflict` için ölçüt v2 ile aynı okumayı
  içeriyor; `strict_conflict` artık kuralla türetiliyor.
- **5. aşama için ikinci bir sayfa çekildi.** `stage0_results/conflict_pairs/validation_round2/`,
  tohum 2026112402, 150 cümle çifti (50 core, 50 benzer negatif, 25 update-only, 25 karantina),
  ilk sayfayla ortak çift yok, 4. aşamanın 40 çifti yok. Araçta bunun için `--exclude-key`,
  `--no-disputed`, `--quota` eklendi (1 test; ilk sayfa aynı baytlarla yeniden üretiliyor). Bu
  sayfa, sayfanın kendi süre kaydıyla doldurulacak doğrulama turu içindir.
- **Yeni test setinin üreticisi yazıldı (iki alt ajan), gerçek kayıt üretilmedi.**
  `hnav/labeling/genset/`: 30 ilişkilik kayıt, 23 değer listesi, kurgusal ad üretimi, depo planı,
  yeniden yazım katmanı (istemler, filtre, yedek kalıplar, üç arka uç), montaj ve hash kaydı.
  Dört test dosyasında 212 test. Tasarım: `paper/PROTOCOL_TESTSET_DESIGN.md` (birinci yazarın
  kararları ve öneriler ayrı işaretli). Kayıtlı tohumlar `--registered-commit` olmadan
  çalışmıyor. Açık: değer listelerinin yazar tarafından denetimi, yeniden yazan model, dokuz
  parça sınırının benchmark parçalayıcısıyla denetimi (bu makinede kurulu değil).
- **Barındırılan model koşucusu yazıldı (alt ajan), model çağrılmadı.**
  `hnav/stage1/hosted_reference.py` (`export`, `run`, `smoke-check`, `score`), 27 test. Dışa
  aktarım, üç depo ve iki kol için 600 istemin 600'ünü kayıtlı Qwen3-4B koşusunun `prompt_sha`
  ve uzunluğuyla bire bir üretti (benchmark parçalayıcısı ile; yedek parçalayıcı kullanılmadı);
  kayıtlı Qwen yanıtları puanlayıcıdan geçirildiğinde 600'de 600 kayıtlı sonuç çıktı. İstem
  boyutu: 6K'da yaklaşık 27 bin, 32K'da 137 bin, 64K'da 155–170 bin karakter. Koşu depo dışında
  boş bir klasörden, düz bir terminalden yapılır; ajan oturumundan ve `--allow-model-calls`
  olmadan çalışmaz. Puan iki biçimde hesaplanır (yanıtın tamamı; ilk satırın ilk on sözcüğü);
  hangisinin esas alınacağı açık. Gerçek çağrı yapılmadan doğrulanamayanlar: bayrakların
  yalıtımı, 170 bin karakterlik istemin kabulü, düşünme düzeyinin çıktı tokenlerine yansıması.
- **NLI ölçümü makaledeki doğrulayıcıyla tek komuta indirildi (alt ajan), koşulmadı.**
  `hnav/labeling/nli_measurement.py`, 21 test; çıktı `stage0_results/conflict_pairs/
  nli_measurement/` (GPU makinesi için komutlar README'de). 2.135 cümle çiftlik seçim ön
  ölçümle aynı; güncelleme çatışmaları karar tablosunun gruplarına ve kuralla türetilen
  `strict_conflict`'e göre ayrılıyor (A 174, B 293, C 1.218, P 7 cümle çifti). Yöntemin kendi
  kod yolu ve 0,90 eşiği, iki yönlü; çift başına skorlar commit edilmiyor. Tablolarda eski insan
  etiketleri "yazarların önceki etiketleri" olarak anılıyor (pilot: ortak yazar; ayrışma
  incelemesi: birinci yazar).
- **İlk doğrulama sayfası iki yazar tarafından ayrı ayrı etiketlendi ve puanlandı.** Her
  etiketleyici yanıtlarına tek başına karar verdi; biri diğerinin yanıtlarını görmedi (yazarların
  24 ve 25 Kasım beyanı). Yanıtlar sayfa dosyasına bir yazılım aracıyla girildi; araç hiçbir
  yanıtı seçmedi. Dosyalar: `validation/validation_sheet.filled.A.answers_only.csv`,
  `validation_sheet.filled.B.answers_only.csv`, `VALIDATION_SUMMARY_SHEET1.md`. Sonuç: `update_conflict` için uyum 150'de 149, κ 0,987;
  `strict_conflict` için 150'de 149, κ 0,964; tek ayrışma V012. Modelin `update_conflict`
  etiketiyle birinci yazar 150'de 150, ortak yazar 150'de 149. Tartışmalı 40 çiftin 40'ında
  ikisi de modelden yana. Bütün kaynakların uyuştuğu 110 çiftte iki etiketleyicinin birlikte çeliştiği
  çift yok (Wilson yüzde 95 üst sınırı 0,034). "Emin değilim" yanıtı yok. Protokoldeki eşikler
  (κ en az 0,80; model için κ en az 0,80 ve uyum en az 0,90) geçildi.
  Dosyalarda bu yüzden yalnız yanıtlar var; sayfanın süre sütunları okuma süresi kaydı
  değildir ve yayımlanan dosyalarda yer almaz. Bu sayfanın okuma süresi kaydı yok.
- **Gün sonu durumu (24 Kasım).** Bu bilgisayarda yerel commit'ler var, hiçbiri gönderilmedi.
  Uzun koşu başlatılmadı; hiçbir model çağrılmadı; yeni test setinden tek kayıt üretilmedi.
  Açık kalanlar ve sıradaki koşular `WEEKLY_PLAN.md` Bölüm 0'da; yeni oturumun nasıl devam
  edeceği `DEVIR_NOTU.md` Bölüm 9'da.

## 2026-11-25

- **Protokoldeki üç değer kararlaştırıldı (birinci yazar) ve protokol dosyalarına yazıldı.**
  `[PARAPHRASER]`: Claude Sonnet 5.5, düşünme düzeyi (effort) high; depolar paralel yeniden
  yazılabilir (depo başına bir süreç). `[HOSTED]`: Claude Opus 5.5, effort medium, tek model;
  Sonnet 5.5 ve Haiku 5.5 önerisi geri çekildi. `[ENCODER]` (ikinci kodlayıcı): bge-m3.
  Dosyalar: `paper/PROTOCOL_TESTSET_DESIGN.md` (`[PARAPHRASER]` maddesi),
  `paper/PROTOCOL_GENERALISATION_ADDITIONS.md` (§4 ekleri), `WEEKLY_PLAN.md`. Yapılmayan: yeniden yazım arka ucunda (`hnav/labeling/genset/paraphrase.py`,
  claude-cli) effort seçeneği henüz yok; ilk deneme çağrısından önce eklenecek. Aboneliğin
  kullanım sınırlarının koşuya yetip yetmediği bilinmiyor; on soruluk denemeden okunacak.
- **Test seti ve yöntem için yön kararı kayda geçti (birinci yazar).** Yöntem, denetimin
  başarısız olacağını gösterdiği yerlerde kayıttan önce iyileştirilecek; eşik sabit bir sayıda
  tutulmayacak, setin kendi kosinüs dağılımından belirlenecek; test setinde değeri kişi olan
  ilişkilerin payı azaltılacak. GPU makinesindeki iş sonraki GPU oturumunda (GPU günü) başlıyor; tarihi belirli değil: birinci yazar 25 Kasım'da saat 01:00 dolayında "yarın" dedi. Dosya:
  `WEEKLY_PLAN.md` Bölüm 0. Kararın nasıl uygulanacağı öneri hâlinde, yanıt bekliyor (aynı
  bölüm).
- **İlk doğrulama sayfasının nasıl doldurulduğuna dair kayıt yeniden yazıldı.** Geçerli metin
  `paper/PROTOCOL_ANNOTATION.md` §6 madde 12. Dosyalar: `paper/PROTOCOL_ANNOTATION.md`,
  `stage0_results/conflict_pairs/validation/README.md`, `WEEKLY_PLAN.md`, bu kayıttaki 24 Kasım
  girişi.
- **Kayıt düzeyindeki sayfa ve üç tutarsızlık için çözüm önerileri protokol eklerine
  yazıldı.** `paper/PROTOCOL_GENERALISATION_ADDITIONS.md`, "Proposed resolutions of
  25 November". Sayfa için: sorgu, dizin, yerleşim, sıra, hangi soruların
  sayılacağı. Protokol dosyaları arasındaki üç tutarsızlık için: hücre başına koşu sayısı;
  "yerel 9B model" = kampanyadaki Qwen3.5-9B, yalnız özgün depolarda; eklenen iki baseline P3
  havuzuna girer. Hepsi öneri; birinci yazarın onayını bekliyor.
- **Test seti tasarımı, yöntemin koduna ve depodaki kampanya sonuçlarına karşı iki kez
  denetlendi (yalnız okuma).** Model koşulmadı, kayıt üretilmedi. Bulgular:
  `paper/PROTOCOL_GENERALISATION_ADDITIONS.md`, "Findings of the design audit of 25 November". Başlıcaları:
  - H1 risk altında: benchmark'ta eskiyen değer neredeyse her zaman gerçek dünyadaki değer;
    kurgusal özneler bu çekimi kaldırıyor ve depodaki hiçbir sayı, bu çekim olmadan yerel
    doğruluğun yüzde 50'nin altında kaldığını göstermiyor.
  - Aynı özelliği farklı sözlerle söyleyen çiftler depodaki veride ham kosinüs 0,83–0,93
    aralığında: 0,94 çalışma noktasının altında, çoğu 0,90 ızgara tabanının da altında.
  - Değeri kişi olan ilişkilerde kosinüs tek kalıpta bile düşük. Kosinüsü en az 0,94 olan
    çatışma çiftlerinin payı: "founded by" yüzde 19, "married to" yüzde 34, "author" yüzde 45.
    Benchmark'ın çatışma çiftlerinin yüzde 31'i kişi değerli (2.388'de 747); tasarımda 20
    ilişkinin 10'u kişi değerli.
  - Benzer kayıtlar NLI denetiminden geçip grupları birleştiriyor: 64K koşusundaki 8 zararlı
    silmenin 8'i böyle.
  - Protokolde üç boşluk: yeniden yazılmış metinde C3'ün uyduracağı etiket yok; P2'nin sayım
    birimi yok; hiçbir ızgara noktası sıfır zarara ulaşmazsa ne yapılacağı yazılı değil.
  - Güç: P1, 300 soruyla iyi güçte (5–8 puan saptanabilir); dilimler yalnız betimleyici; P3
    zayıf güçte.
- **Plan, kayıt ve devir notu 25 Kasım, saat 01:00 dolayındaki duruma getirildi.** `WEEKLY_PLAN.md` (Bölüm 0 ve 8
  yeniden yazıldı; 1., 3., 4. ve 7. bölümlerde 25 Kasım'a göre düzeltme ve tarihli durum
  notları), bu dosya, `DEVIR_NOTU.md`
  Bölüm 10.
- **Durum (25 Kasım, saat 01:00 dolayı).** Commit'ler yerel, hiçbiri gönderilmedi. Hiçbir model
  çağrılmadı, uzun koşu başlatılmadı, yeni test setinden tek kayıt üretilmedi; protokol
  kaydedilmedi. Yanıt bekleyen öneriler ve sıradaki koşular `WEEKLY_PLAN.md` Bölüm 0'da; yeni
  oturumun nasıl devam edeceği `DEVIR_NOTU.md` Bölüm 10'da.

## 2026-11-25, gecenin devamı (24–25 Kasım gecesi, 25 Kasım'ın ilk saatleri)

Bu gecenin bütün sayıları sh_6k ve sh_32k kalibrasyon depolarında, kalıp cümlelerde, ham
kosinüsle ve doğrulama adımı gereken yerde en kötü durum vekiliyle ("aynı ilişkideki her çift
doğrulamadan geçer") elde edildi. Yön gösterirler; gerçek eleğin (beyazlatılmış kosinüs, yuva
sondası, NLI) sonucu değildirler. Gerçek elek GPU makinesinde ölçülecek. Yeniden yazılmış
metinde hiçbir şey ölçülmedi. Hiçbir cevaplayıcı, yeniden yazan, gömme ya da NLI modeli
çağrılmadı; kayıtlı bir depodan tek kayıt üretilmedi; sh_64k hiçbir seçim için kullanılmadı.
Yöntemin varsayılan davranışı değişmedi: her yeni davranış, varsayılanı depodaki çıktıları
aynen üreten bir seçenek; depodaki artefakt aynı parmak iziyle (`335b4540…`) yükleniyor.

- **Geliştirme aşaması kararı (birinci yazar, 25 Kasım'ın ilk saatleri).** Kayıttan önce geliştirme
  aşamasına geçilir; gece paralel ajanlarla çalışılır; GPU işi sonraki GPU oturumunda (GPU günü). Hedef, yöntemin
  yeni sette çalışması.
- **Silme kuralları yazıldı ve kalibrasyon depolarında yeniden oynatıldı.**
  `hnav/core/supersession.py` (`plan_deletions`; kurallar `component` (bugünkü),
  `direct_edge`, `nearest_partner`, `nearest_margin`, `mutual_nearest`, `best_earlier`,
  `one_to_one`, `nearest_component`), seçenek `ReadGate(deletion_rule=…)`, varsayılan
  `component`; `hnav/stage1/detector_gap.py` kuralı çalışma noktasından okur. Yeniden oynatma:
  `hnav/stage1/dev_rule_replay.py`; sonuçlar `stage0_results/dev_method/rule_replay/`. Silinen eskimiş kayıt / zararlı silme:

  | Depo, ham kosinüs eşiği | `component` | `nearest_partner` | `mutual_nearest` | Tavan |
  |---|---|---|---|---|
  | sh_32k, 0,90 | 695 / 272 | 788 / 38 | 785 / 14 | 792 |
  | sh_32k, 0,94 | 631 / 43 | 640 / 13 | 637 / 6 | 639 |
  | sh_6k, 0,94 | 117 / 6 | 118 / 3 | 117 / 3 | 118 |

  Hiçbir kural sıfır zarara ulaşmıyor. Kayıt başına karar veren kurallarda
  (`nearest_partner`, `nearest_margin`, `mutual_nearest`) kalan her zararlı silme, anahtarının
  tek kaydı olan ve sonraki bir benzer kayda bağlanan bir kayıt. `direct_edge` zararın çoğunu
  bırakıyor (sh_32k, 0,90: 151).
- **Depoya göreli benzerlik yazıldı ve ölçüldü.** `hnav/core/local_scaling.py` (CSLS, yerel
  marj, satır z-skoru, karşılıklı sıra, eşik kuralları), `hnav/stage1/select_threshold_rule.py`
  (0,80–0,96 ızgarası; sıfır zarar, sonra en yüksek geri çağırma; işaretli yedek),
  `hnav/stage1/dev_scaling_analysis.py`; sonuçlar `stage0_results/dev_method/scaling/`. Ham kosinüs → CSLS:
  - benzer kayıtlara karşı AUROC: 0,9856 → 0,9970 (sh_6k), 0,9905 → 0,9992 (sh_32k);
  - sıfır yanlış kabulde geri çağırma: yüzde 7,5 → 70,6 (sh_6k), yüzde 0,7 → 20,1 (sh_32k);
  - sh_32k'da kişi değerli çiftlerde geri çağırma (kayıt başına 0,5 çiftlik etiketsiz eşikte):
    yüzde 78,4 → 98,2 ("was founded by" 72 → 100, "is married to" 75 → 100);
  - neredeyse aynı özneleri olan ilişkilerde düşüş: "head of state" yüzde 100 → 80, "was
    developed by" yüzde 100 → 87,5;
  - bugünkü `component` kuralıyla gevşek eşiklerde zarar artıyor (0,88 noktasında 390'a karşı
    906).
- **İkisi birlikte ve kalan zarar ölçüldü.** `hnav/core/pair_isolation.py`,
  `hnav/stage1/dev_combined_replay.py`; sonuçlar `stage0_results/dev_method/combined/`. İki depo birlikte (995 eskimiş kayıt), silinen eskimiş / zararlı:
  - 0,90 noktası: CSLS + `component` 885 / 396; CSLS + `mutual_nearest` 986 / 73; ham +
    `mutual_nearest` 937 / 21;
  - eşit geri çağırmada (yüzde 96,7) ölçekleme güvenlik katmıyor: 34'e karşı 35 zararlı;
  - sıkı uçta geri çağırma katıyor: 0,94 noktasında 803 / 9'a karşı 754 / 9; kişi değerli 227
    kaydın 145'i 0 zararlıyla, hamda 95'i 1 zararlıyla;
  - hiçbir yalıtım koruması, geri çağırmanın yarısını kaybetmeden sıfır zarara ulaşmıyor
    (zararsız en iyi ayar: 995'te 498); yüzde 90 ve üstü geri çağırmada en küçük zarar 13;
  - ham 0,90 noktasında kalan 21 zararlı silmenin 20'sinde iki kayıt, adları birbirine
    benzeyen iki özne için aynı değeri söylüyor;
  - seçim kuralının yedeği 24 (benzerlik, kural) bileşiminin 24'ünde devreye giriyor.
- **Sözler değiştiğinde kimlik için adaylar yazıldı; yalnız benzetimde denendi.**
  `hnav/geometry_filter/identity_candidates.py` (kalıp yönünün çıkarılması, değer tümleyeni
  kosinüsü, yerel merkezleme, enerji sondası, `measure_store`),
  `hnav/geometry_filter/synthetic_bed.py`; sonuçlar `stage0_results/dev_method/synthetic_bed/`. Bunlar benzetim sayılarıdır; gerçek gömmeler hakkında kanıt
  değildir. Farklı kalıplı sürümlerde sıfır yanlış kabulde geri çağırma, görülmüş / görülmemiş
  ilişkiler: bugünkü elek 0,03 / 0,12; kalıbı çıkarılmış kosinüs 0,52 / 0,47; yerel merkezleme
  0,83 / 0,90; yerel merkezleme ve değer çıkarma 0,93 / 0,98; CSLS 0,05 / 0,03. Benzer kaydın
  öznesi anahtarın öznesine yakın olduğunda ya da değer kısmı özne kısmından ağır bastığında
  benzetimde bütün adaylar başarısız.
- **Kalıp ayrıştırıcısı olmadan yeniden uydurma yazıldı; sayı ölçülmedi.**
  `hnav/geometry_filter/construction_labels.py`, `hnav/geometry_filter/refit_from_labels.py`
  (komut satırı), `geo_artifact.py`'nin davranışı koruyan bölünmesi.
  "Mevcut yordam"ın dokuz yorumu (I1–I9) modülün belge dizgisinde, protokolün yazması için
  listeli. Yalnız oyuncak depolarda denendi.
- **İlişki tablosu ve değer havuzları güncellendi.** Kişi değerli ilişkiler 20'de 6. Görülmüş:
  "author", "founded by", "married to" benchmark sıklığıyla kaldı; "CEO" ve "head coach"
  yerine "plays the position of" ve "was developed by". Görülmemiş: ikisi tohumlu çekilişle
  çıkarıldı, yerine "The highest mountain of" ve "The official flower of". Puanlayıcının
  normalleştirmesinden sonra alt dizgi kuralı testle zorlanıyor. Dosyalar:
  `hnav/labeling/genset/data/`, `stage0_results/dev_method/relations/`,
  `paper/PROTOCOL_TESTSET_DESIGN.md` §1. Ölçülen: 2.388 core çiftin 747'si
  kişi değerli (yüzde 31,3); 2.670 güncelleme çatışmasının 1.892'si çok değerli ilişkide
  (yüzde 70,9). Yapılmayan: hiçbir havuz girdisi bir kaynağa karşı denetlenmedi.
- **Üreticiye geliştirme bölmesi eklendi; `dev1` ve `dev2` planları çıkarıldı.**
  `hnav/labeling/genset/`, `stage0_results/genset_dev/` (`README.md`,
  `chunk_budget.json`, `dev1/`, `dev2/`). Geliştirme bölmesi `dev1`–`dev9`,
  tohumlar 2026112501–2026112509, küçük ve tam boy; özneler ayrılmış bir ad bölümünden;
  yalnız kalibrasyon ilişkileri ve havuzların kalibrasyon yarıları. Benzer kayıtların yarısı
  anahtarının kalıbını alıyor; kalıp koşulu kişi değerli ve çok değerli ilişkilerin içinde
  dengeli; kalıp ikizleri; yeniden yazan istemci için `--effort`; sözcük sınırı 30 → 22;
  değerler puanlayıcının normalleştirmesinden sonra karşılaştırılıyor. Planlar: `dev1` 326
  kayıt, 100 soru, 60 ikiz çifti; `dev2` 1.250 kayıt, 400 soru, 200 ikiz çifti. Yalnız plan
  var; hiçbir kayıt yeniden yazılmadı. Benchmark parçalayıcısıyla ölçülen: 1.250 kayıtlık depo
  kayıt başına 23 sözcüğe kadar dokuz parçaya sığıyor (30 sözcükte on iki parça); parçalayıcı
  her parça sınırında bir kaydın sıra numarasını cümlesinden ayırıyor (5 sınırın 5'inde),
  dolayısıyla dokuz parçalı bir depoda yaklaşık 8 kayıt sayfaya numarasız ulaşır (bu son sayı
  çıkarım).
- **Üretilen bir depoyu benchmark hattından geçiren yol yazıldı; gerçek koşu yok.**
  `hnav/labeling/genset/export_benchmark_item.py`, `hnav/stage1/store_labels.py`,
  `pipelines/_shared/custom_store.py`, `pipelines/dev_store/run.py` ve `analyse.py`,
  `pipelines/DEV_STORE_RUNBOOK.md`. Depodaki çağrı başına
  sürelerden tahmin (ölçüm değil): 800 çağrı Qwen3-4B'de yaklaşık 85, Phi-4-mini'de yaklaşık
  44 dakika.
- **Katı puan yazıldı ve kampanya yeniden puanlandı.** `hnav/stage1/strict_score.py`,
  `hosted_reference.py score` içine eklendi; `stage0_results/strict_score/`. 50 koşu (3 VOID klasörü listelendi, puanlanmadı): standart puan her hücrede
  aynen yeniden üretildi; katı puan 11 yanıtı reddediyor (10'u iç içe değerli tek bir soruda
  "rugby union", 1'i iki değeri birden söylüyor); 150 karşılaştırmanın hiçbirinde işaret ya da
  anlamlılık değişmiyor. Yeniden puanlanan sh_64k yanıtları raporlamadır, seçim değil.
- **Makale taslağında bir düzeltme.** `paper/hnav_geo_draft.tex` satır 128: sh_6k yerel
  doğrulukları yanlış modellerin karşısına yazılmıştı; tablo doğruydu.
  Bildirildi, değiştirilmedi: benzersiz katmanda "en çok bir soru" (satır 61, 319, 399) yalnız
  net farkta geçerli, uyumsuz çiftler 3/3'e çıkıyor; `MULTIMODEL_SUMMARY.md` her `hnav_geo`
  sh_64k hücresini VOID gösteriyor (8 zararlı silme), taslak 8'i yalnız Sınırlılıklar'da anıyor.
- **Hata kurgusal öznelerde görülmezse ne yapılacağı çalışıldı (yalnız okuma) ve öneri olarak
  yazıldı.** `paper/PROTOCOL_GENERALISATION_ADDITIONS.md`, "If the error does not appear on
  fictitious subjects". Öneriler: H1 yüzde 50 çıtası yerine oracle'a göre
  açıklık olarak yazılır; yalnız sh_262k'da geçen anahtarlardan, üç koşullu (eski değer gerçek,
  yeni değer gerçek, kurgusal) ek bir gerçek özne katmanı; ilk geliştirme ölçümü için karar
  kuralı. Tablolanan kanıt (kalibrasyon depoları): yeni olgu sona taşındığında Qwen3-4B 74
  yanıtın 54'ünde ve 65 yanıtın 32'sinde yine eski değeri veriyor. Çıkarım (ölçüm değil):
  kurgusal öznelerde yerel doğruluğun en az bir modelde yüzde 50'nin üstüne çıkması, çıkmamasından
  daha olası.
- **Protokol dosyaları güncellendi (hepsi öneri).** `PROTOCOL_GENERALISATION_ADDITIONS.md`:
  denetim bulguları, kişi değerli ilişkiler, katı puan, yukarıdaki çalışma.
  `PROTOCOL_TESTSET_DESIGN.md`: ilişki tabloları ve §9 (üreticinin değiştirdikleri).
- **GPU günü için ölçüm betiği ve günün sırası yazıldı; sayı ölçülmedi.**
  `hnav/stage1/dev_measure.py`: tek komut; gömer, kurulum etiketlerinden çift sınıfına göre
  skor dağılımları, NLI geçme oranları, her benzerlik ve kural için silme yeniden oynatması,
  depodaki eleğin sh_6k ve sh_32k'daki koşusu, tut-ya-da-bırak tablosu; sh_64k'yı, sh_262k'yı
  ve kayıtlı depoları reddeder; deneme çıktıları veri diye okunamaz. Günün sırası:
  `pipelines/DEV_DAY_RUNBOOK.md`. Deneme yolu baştan sona
  yaklaşık 11 saniyede çalıştı. Yapılmayan: kimlik adayları yalnız skor olarak giriyor,
  yeniden oynatma ekseni değil; depoya göreli benzerlikle yeniden uydurma için komut yok;
  `pipelines/dev_store/run.py` için silme planı dosyası yok; günün 8. adımındaki sayfa
  düzeyinde `detector_gap.py` komutu yazıldı, hiç koşulmadı.
- **Bütün test takımı, parçalayıcının paketleriyle koşuldu.**
  `heavy pytest -- uv run --no-project --with pytest --with numpy --with scikit-learn --with nltk --with tiktoken python -m pytest -p no:cacheprovider hnav/tests/ -q`:
  ölçüm betiğinin kendi testleri (25 test) eklenmeden önce 1.356 geçti, 3 atlandı.
- **Plan, kayıt ve devir notu 25 Kasım, saat 02:30 dolayındaki duruma (gece oturumunun sonu) getirildi.** `WEEKLY_PLAN.md` (Bölüm 0 ve 8
  yeniden yazıldı; 3., 4. ve 7. bölümlerde tarihli durum notları), bu dosya, `DEVIR_NOTU.md`
  Bölüm 11, `CLAUDE.md` (yeni yerlere işaretler).
- **Gece sonu durumu.** Commit'ler yerel, hiçbiri gönderilmedi. Protokol kaydedilmedi; kayıt
  tarihi belirlenmedi, geliştirme aşamasını izleyecek. GPU gününün sırası, bir adayın hangi
  ölçütle tutulacağı ve birinci yazarı bekleyenler `WEEKLY_PLAN.md` Bölüm 0'da; yeni oturumun
  nasıl devam edeceği `DEVIR_NOTU.md` Bölüm 11'de.

## 2026-11-30

- **24 Kasım öğleden sonrasından 25 Kasım'ın ilk saatlerine kadarki işler depoya gönderildi.**
  24 Kasım 15:51'e kadarki commit'ler olduğu gibi; sonrası, son durumdan alana göre ayrılmış
  birkaç commit olarak (commit tarihi 30 Kasım; işlerin tarihleri bu dosyadaki kayıtlardadır).
  Ara commit'lerin kimlikleri yayımlanmadığı için bu dosyanın 25 Kasım bölümlerinden
  çıkarıldı. İlk doğrulama sayfasının dosyaları yalnız yanıtları taşıyacak biçimde düzenlendi
  (`validation_sheet.filled.A.answers_only.csv`, `…B.answers_only.csv`); özet aynı komutla
  yeniden üretildi, sayılar aynı (`update_conflict` κ 0,987, `strict_conflict` κ 0,964).
  Gönderimden önce bütün test takımı koşuldu.
- **Devir notuna Bölüm 12 eklendi:** oturumun özeti, depoyla gelmeyenler, başka bilgisayarda
  nasıl devam edileceği.
- **Hoca için `strict_conflict` karar tablosunun açıklaması yazıldı** (İngilizce, B2 düzeyi,
  örnek cümlelerle; claude.ai'de bir belge, depoda değil). Ortak yazarın onayı bekleniyor.
- **Yeniden yazım istemcisi Windows'ta çalışır hale getirildi** (`f9f2675`). `paraphrase.py`:
  `fcntl` yoksa kilit `msvcrt` ile; çıktı UTF-8 okunur; POSIX davranışı değişmedi.
  `.gitattributes`: üreticinin girdileri ve geliştirme depoları her bilgisayarda LF. Dizüstünde
  `core.autocrlf=true` yüzünden bu dosyalar CRLF açılıyordu; düzeltmeden sonra dört planın
  özeti README'dekiyle aynı. Windows'ta `test_genset_paraphrase.py` 96 geçti; sahte CLI'yi
  POSIX betiği olarak kuran 4 test orada çalışamaz (değiştirilmedi).
- **Geliştirme depoları yeniden yazıldı** (GPU gününün 2. adımı, dizüstünde; birinci yazar,
  ajan oturumu dışında düz PowerShell'den; Sonnet 5.5, effort high, Claude Code 2.1.332).
  `dev1` 326/326 (246 model, 80 kalıptan kopya), `dev1` ikizleri 120/120, `dev2` 1.250/1.250
  (949 model, 300 kopya, 1 yedek kalıp), `dev2` ikizleri 400/400 (399 model, 1 yedek kalıp).
  İki yedek kayıt, modelin üç denemede de "its" zamirini kullanması yüzünden; işaretli. Bir
  partinin cevabı bozuk JSON geldi, yeniden denendi. Her çağrıda kayıtlı model
  `claude-sonnet-5-5`; dört koşunun liste fiyatı tahmini yaklaşık 2,04 ABD doları (abonelik,
  ödenen tutar değil). Commit'ler `80f3b31`, `b613649`.
- **Depolar birleştirildi** (3. adım, model yok; `11107f5`). Parça bütçesi iki depoda da
  doğrulandı (`dev1` 2, `dev2` 5 parça; en uzun kayıt 13 ve 14 kelime). GPU gününden önce
  okunacak iki not: parça sınırında sıra numarası kaydından ayrılan kayıtlar `dev1`'de 1
  (sorulan bir `new` kaydı), `dev2`'de 4 (3'ü sorulan); bazı ilişkilerde ayrı kalıp sayısı az
  (`dev1` c02: 16 kayıtta 2; `dev2` c01: 67 kayıtta 4, en büyük kalıp 31 kayıt). Aynı maskeli
  kalıbı paylaşan benzer çiftler: `dev1` 160'ta 91 (62'si tasarımla), `dev2` 600'de 308
  (222'si tasarımla).

## 2026-12-05

- **Karar tablosu ortak yazarca onaylandı** (birinci yazarın bildirimi, 5 Aralık; onayın kendi
  tarihi kayıtlı değil). D1 evet, D2 evet, D3 onay, D4 hayır ve iki istisna (ilk yayıncı, özgün
  dil) olduğu gibi kaldı; `strict_by_rule_labels.csv` değişmedi (746/2.637 çift kimliği,
  441/1.692 cümle çifti). Ölçüt v2'nin `strict_conflict` paragrafı bu tabloya dayandığı için o
  kısım da onaylı; [R1]–[R4] seçimlerinin onayı hâlâ bekleniyor. `decision_table.csv`'deki
  "co-author's signature is pending" notu, tablo kodun girdisi olduğu için değiştirilmedi.
