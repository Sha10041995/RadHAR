# DSP revision — GPU eksperimentlari: ishga tushirish ko'rsatmasi

Bu papkadagi uchta skript muharrirning uchta e'tirozini yopadi:

| Skript | Nima qiladi | Qayerda |
|---|---|---|
| `build_legacy_dataset.py` | Original (nuqsonli) voxelizatsiya bilan datasetni quradi. Original sikl bilan bit-aniqligini tekshiradi. | CPU, bir marta |
| `run_revision.py` | Barcha GPU o'qitishlarni navbat bilan bajaradi. To'xtatib, keyin davom ettirsa bo'ladi. | GPU, bir necha kecha |
| `analyze_revision.py` | Paired testlar, McNemar, bootstrap va rasmlar | CPU (buni men qilaman) |

Hamma buyruqlar **`C:\Users\user\RadHAR2\RadHAR`** papkasidan, odatdagi conda muhitingizda (PyTorch bor muhit) ishga tushiriladi:

```
cd C:\Users\user\RadHAR2\RadHAR
```

## 1-qadam. Legacy datasetni qurish (bir marta, ~15–40 daqiqa, ~38 GB joy)

```
python src\revision\build_legacy_dataset.py --split Test  --verify 200 --workers 6
python src\revision\build_legacy_dataset.py --split Train --verify 200 --workers 6
```

Har birida `VERIFY vs original loop: 200/200 frames bit-exact` chiqishi shart. Agar 200/200 bo'lmasa, to'xtating va menga yozing. Natija `extracted\test_legacy` va `extracted\train_legacy` papkalariga yoziladi.

## 2-qadam. Navbatni tekshirish

```
python src\revision\run_revision.py --dry-run --tier all
```

50 ta run ko'rinishi kerak va hammasi `todo` holatida bo'ladi. Agar `NO DATA` chiqsa, 1-qadam tugamagan.

## 3-qadam. O'qitish (kechalari)

```
python src\revision\run_revision.py --tier 1      :: 1-kecha: 15 run (eng muhimi)
python src\revision\run_revision.py --tier 2      :: 2-kecha: 10 run
python src\revision\run_revision.py --tier 3      :: 3-kecha va keyin: 25 run
```

| Tier | Nima | Run soni |
|---|---|---|
| 1 | CNN+BiLSTM: tuzatilgan va legacy voxel, file split va leaky window split; seed 0–4 | 15 |
| 2 | Flattened BiLSTM baseline va CNN+Transformer; seed 0–4 | 10 |
| 3 | Yuqoridagi hammasi uchun seed 5–9 | 25 |

- Birinchi run tugagach, ekranda `ETA ~… h` chiqadi. Shu raqamni menga ayting, qolgan vaqtni hisoblab beraman.
- Istalgan payt **Ctrl+C** bilan to'xtatish mumkin. Qayta ishga tushirganda tugagan run'lar o'tkazib yuboriladi, faqat ayni paytda ketayotgan run qaytadan boshlanadi.
- Noutbuk zaryadga ulangan bo'lsin, uyqu rejimi (Sleep) o'chirilgan bo'lsin.
- CNN+BiLSTM run'larida test aniqligi har epoxada qo'shimcha o'lchanadi (bu faqat tahlil uchun, checkpoint tanlashda ishlatilmaydi). Shuning uchun bu run'lar biroz uzoqroq davom etadi.

## Natijalar

Hammasi `results\revision\` papkasiga tushadi: `runs.csv`, `preds\`, `curves\`. Menga hech narsa yuborish shart emas, papka ulangan bo'lsa o'zim o'qiyman.

## Oldindan tekshirilgan narsalar

- Legacy voxelizator Test ma'lumotida original sikl bilan 150/150 kadrda bit-aniq chiqdi, oynalar soni 3565 (mavjud test to'plami bilan bir xil).
- Mavjud `extracted\test` tuzatilgan voxelizatsiyaga kadrma-kadr mos keladi.
- Legacy va tuzatilgan datasetlarda oynalar tartibi har xil bo'lishi mumkin. Tahlil ularni (yozuv, yozuv ichidagi oyna raqami) bo'yicha juftlaydi va buni tekshiradi.
