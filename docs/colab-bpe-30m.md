# راهنمای Tia BPE 30M برای Google Colab

این مسیر آزمایشی مستقل از مدل Byte-Level فعلی است و فایل‌ها و checkpointهای قبلی را تغییر نمی‌دهد.

## مشخصات
- Tokenizer: Byte-Level BPE با 8,192 شناسه
- Transformer: 8 لایه، 8 سر، عرض 512، زمینه 512
- اندازه تقریبی: 29.6 میلیون پارامتر
- ذخیره توکن‌ها: uint16
- تقسیم داده: در سطح مقاله، با 2% اعتبارسنجی و هش قطعی محتوا
- Mixed precision: روی T4 از FP16 با GradScaler استفاده می‌شود
- ذخیره‌سازی: latest.pt و best.pt به همراه حالت optimizer و scaler
- Resume: از آخرین مرحله checkpoint؛ فایل tokenizer با SHA-256 اعتبارسنجی می‌شود

## منبع داده و مجوز
منبع پیش‌فرض:
https://huggingface.co/datasets/AIgenius1/persian-pretraining-dataset

این مجموعه متن کامل ویکی‌پدیای فارسی را در حدود 1.07 میلیون رکورد و 2.24 GB ارائه می‌کند و مجوز اعلام‌شده آن CC BY-SA 4.0 است. هنگام بازنشر داده یا آثار مشتق‌شده، انتساب و شرایط ShareAlike را رعایت کنید. این مخزن داده خام را در GitHub ذخیره نمی‌کند.

## مسیر Colab
نوت‌بوک آماده:
notebooks/Tia_BPE_30M_Colab.ipynb

1. در Colab یک runtime دارای GPU انتخاب کنید.
2. سلول نصب، اتصال Drive و clone شاخه bpe-30m-colab را اجرا کنید.
3. سلول دریافت داده را اجرا کنید. فایل JSONL روی Drive ساخته می‌شود و دانلود با اجرای مجدد قابل ادامه است.
4. BPE tokenizer را روی کل corpus آموزش دهید.
5. مقاله‌ها را به train.bin و val.bin تبدیل کنید.
6. آموزش را آغاز کنید. اگر latest.pt وجود داشته باشد، سلول با --resume ادامه می‌دهد.

## دستورات CLI

دریافت داده:
```bash
python -m tia_ai.language_model.download_persian_wikipedia --output /content/drive/MyDrive/TiaAI_BPE/datasets/persian_wikipedia.jsonl
```

آموزش tokenizer:
```bash
python -m tia_ai.language_model.bpe_tokenizer --corpus /content/drive/MyDrive/TiaAI_BPE/datasets/persian_wikipedia.jsonl --output /content/drive/MyDrive/TiaAI_BPE/tokenizer/tokenizer.json --vocab-size 8192
```

آماده‌سازی:
```bash
python -m tia_ai.language_model.bpe_prepare --corpus /content/drive/MyDrive/TiaAI_BPE/datasets/persian_wikipedia.jsonl --tokenizer /content/drive/MyDrive/TiaAI_BPE/tokenizer/tokenizer.json --output-dir /content/drive/MyDrive/TiaAI_BPE/tokens
```

آموزش:
```bash
python -m tia_ai.language_model.bpe_train --config configs/persian_bpe_30m.json --data-dir /content/drive/MyDrive/TiaAI_BPE/tokens --tokenizer /content/drive/MyDrive/TiaAI_BPE/tokenizer/tokenizer.json --output-dir /content/drive/MyDrive/TiaAI_BPE/checkpoints --steps 100000 --batch-size 4 --sequence-length 512 --grad-accum 2 --eval-interval 1000 --device cuda --precision auto
```

برای ادامه، همان دستور را با `--resume` اجرا کنید. مقدار `--steps` هدف نهایی است، نه تعداد گام‌های اضافه.

## محدودیت‌ها
- مدل 30M یک آزمایش مناسب‌تر برای T4 است، نه هم‌ارز ChatGPT.
- مدل پایه فقط next-token prediction را یاد می‌گیرد؛ instruction tuning و ارزیابی مکالمه مرحله‌های جدا هستند.
- اجرای 100,000 مرحله ممکن است از محدودیت نشست رایگان Colab فراتر برود. پس از قطع نشست، checkpoint را در Drive نگه دارید و دوباره resume کنید.
- 1B در این نوت‌بوک اجرا نمی‌شود و به سخت‌افزار چندده‌گیگابایتی بسیار قوی‌تر نیاز دارد.
