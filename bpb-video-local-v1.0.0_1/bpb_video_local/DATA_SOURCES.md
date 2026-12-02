# Тестові дані: джерела та ліцензії

Для функціонального тестування використано два відкриті файли з каталогу `examples/media`
репозиторію OpenPose (Carnegie Mellon University), зафіксований коміт
[`5c5d96523ef917bd30301245fdc8343937cae48d`](https://github.com/CMU-Perceptual-Computing-Lab/openpose/tree/5c5d96523ef917bd30301245fdc8343937cae48d/examples/media)
(2 серпня 2024 р.).

| Фрагмент | Файл | Пряме посилання | SHA-256 |
|---|---|---|---|
| 1 | `COCO_val2014_000000000415.jpg` (359 × 640, тенісист) | [raw](https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/5c5d96523ef917bd30301245fdc8343937cae48d/examples/media/COCO_val2014_000000000415.jpg) | `018bcbe9298485075ba53142a3822a5676cc7be7e09018d9e54c8eaeffcfa85b` |
| 2 | `video.avi` (205 кадрів, 50 кадр/с, 1280 × 720, H.264; дві особи в тісному контакті серед перехожих) | [raw](https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/5c5d96523ef917bd30301245fdc8343937cae48d/examples/media/video.avi) | `b73a09ea84c950383e0c354efcca019c33fdc0019850a12cdf00bc1ea827a30b` |

Фрагмент 1 – це не сам файл, а відео, створене з нього скриптом `repro/make_static_clip.py`
(90 кадрів, 30 кадр/с, ширину обрізано до 358 пікселів, випадкові цілі зсуви від −4 до 4 пікселів по x і y,
seed 2026, кодек FFV1 без втрат). Зсуви кожного кадру записуються у `test_media/fragment1_static_shifts.csv`.

## Умови використання
- **Репозиторій OpenPose**, разом із якими поширюються обидва файли, має ліцензію
  «OpenPose: Multiperson Keypoint Detection Software License Agreement – Academic or non-profit organization
  noncommercial research use only» (CMU): дозволено лише некомерційне дослідницьке використання,
  без права подальшого поширення. Тому файли **не входять** до цього репозиторію: їх завантажує
  `repro/get_test_media.py` із перевіркою SHA-256.
- **Зображення `COCO_val2014_000000000415.jpg`** походить із набору COCO (Lin et al., 2014). За умовами
  використання COCO консорціум не володіє авторськими правами на зображення, а їх використання має
  відповідати умовам Flickr (https://cocodataset.org/#termsofuse).
- **Джерело відео `video.avi`** у репозиторії OpenPose не зазначено.
- Кадри з обох файлів не публікуються; у `results/` зберігаються лише числові показники
  (кути, видимість, час обробки). Ідентифікувати зображених осіб не намагалися.

Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014).
Microsoft COCO: Common objects in context. In *Computer Vision – ECCV 2014* (pp. 740–755). Springer.
https://doi.org/10.1007/978-3-319-10602-1_48
