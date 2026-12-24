# Dinle

> Turkish live dictation for Windows: press Ctrl+Shift+D, speak, and the text is typed into whatever window is active. Runs locally with Whisper on CPU, NVIDIA or AMD/Intel GPUs.

`Ctrl+Shift+D` tuşuna basıp konuşuyorsunuz, söyledikleriniz o an açık olan pencereye yazılıyor. Tarayıcı, Word ya da kod editörü fark etmiyor. Aynı tuşla duruyor. Ses bilgisayardan çıkmıyor, tanımayı bilgisayarınızda çalışan Whisper modeli yapıyor.

## Kurulum

Windows 11 ve Python 3.11 gerekir.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
run.bat
```

İlk açılışta seçili Whisper modeli iner. Program görev çubuğunun sağındaki simgeden yönetiliyor, mikrofon ve model oradan değişiyor.

## Ayarlar (`.env`)

| Ayar | Anlamı | Varsayılan |
|---|---|---|
| `DINLE_LIVE_MODEL` | `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo` | `large-v3-turbo` |
| `DINLE_LIVE_LANGUAGE` | Konuşulan dil | `tr` |
| `DINLE_DEVICE` | `cpu`, `cuda` (NVIDIA) ya da `directml` (AMD ve Intel de olur) | `cpu` |
| `DINLE_LIVE_COMPUTE_TYPE` | `int8`, `int8_float32`, `float16` | `int8` |
| `DINLE_LIVE_TRAILING_SILENCE_SECONDS` | Kaç saniye susunca yazsın | `0.32` |
| `DINLE_LIVE_MAX_CHUNK_SECONDS` | Susmasanız da en geç kaç saniyede yazsın | `1.4` |
| `DINLE_LIVE_SILENCE_THRESHOLD` | Mikrofon sesi kısıksa düşürün | `0.004` |

İşlemci yavaş kalırsa `small` ile başlayın.

## Nasıl çalışıyor

1. Mikrofon sesi 120 milisaniyelik dilimlerle okunur.
2. Ses düzeyine bakılarak konuşma ile sessizlik ayrılır. Konuşma başlamadan önceki 0,12 saniye de saklanır, ilk hece kaybolmaz.
3. Kısa bir sessizlikte ya da 1,4 saniye dolunca parça Whisper'a gider.
4. Gelen metin klavyeden yazılır gibi açık pencereye gönderilir. Pano kullanılmaz, kopyaladığınız şey yerinde kalır.

İşlemci ve NVIDIA'da [faster-whisper](https://github.com/SYSTRAN/faster-whisper), AMD ve Intel kartlarda `transformers` ile `torch-directml` kullanılıyor.

## İsteğe bağlı: metin düzeltme

`python -m dinle.gradio_ui` ses kaydını metne çeviren bir sayfa açar. `.env` içine kendi MiniMax anahtarınızı yazarsanız bu sayfa metni yazım ve noktalama için MiniMax'a gönderir. Anahtar yoksa hiçbir şey gönderilmez. Canlı dikte bu özelliği kullanmaz.

## Testler

```bash
python -m pytest tests
```

MIT lisansı.
