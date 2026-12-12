"""
Ortak ayarlar ve yazarların kodunun içe aktarılması.

Temel makalenin (Sportelli vd., 2026) Zenodo paketindeki kod değiştirilmeden
kullanılır: veri yükleme, veri bölmeleri, CNN modeli, Swin-T fabrikası,
eşik seçme ve değerlendirme fonksiyonları doğrudan yazarların dosyalarından gelir.
Bu dosya yalnızca yolları ayarlar ve o fonksiyonları tek yerden dışa açar.
"""

import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
ZENODO = DATA / "raw" / "zenodo-hazelnut-xray-1.0.0"
YAZAR_KOD = ZENODO / "code"
IMAGES = ZENODO / "data" / "images"
INITIAL_CSV = ZENODO / "data" / "labels_initial.csv"
REASSESSED_CSV = ZENODO / "data" / "labels_reassessed.csv"
REFERANS_JSON = ZENODO / "results" / "results_reference.json"

MODELS_DIR = REPO / "models"
RESULTS_DIR = REPO / "results"
FIG_DIR = RESULTS_DIR / "figures"

SPLIT_SEEDS = [42, 123, 456, 789, 2024]

if not YAZAR_KOD.exists():
    raise SystemExit(
        "Veri paketi bulunamadı. Önce `python src/veri_indir.py` çalıştırın."
    )

# Yazarların `src` paketi (code/src) içe aktarılabilsin
if str(YAZAR_KOD) not in sys.path:
    sys.path.insert(0, str(YAZAR_KOD))

from src.data import create_data_loaders, load_dataset, get_transforms  # noqa: E402
from src.models import BinaryNutCNN  # noqa: E402
from src.utils import set_seed  # noqa: E402


def _yazar_deney_modulu():
    """code/experiments/split_rotation.py dosyasını modül olarak yükler.

    Dosya içe aktarılırken çalışma klasörünü değiştirdiği için eski klasöre
    geri dönülür.
    """
    eski = os.getcwd()
    spec = importlib.util.spec_from_file_location(
        "yazar_split_rotation", YAZAR_KOD / "experiments" / "split_rotation.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.chdir(eski)
    return mod


yazar = _yazar_deney_modulu()

# Yazarların fonksiyonları (değiştirilmeden)
split_by_sample_id_frozen = yazar.split_by_sample_id_frozen
find_best_threshold = yazar.find_best_threshold
eval_binary = yazar.eval_binary
make_cnn = yazar.make_cnn
make_swin_frozen = yazar.make_swin_frozen
MODEL_INIT_SEED = yazar.MODEL_INIT_SEED
NUM_EPOCHS = yazar.NUM_EPOCHS
BATCH_SIZE = yazar.BATCH_SIZE


def bolmeli_veri(seed, kosul="reassessed"):
    """Yazarların protokolüyle bölünmüş veri çerçevesi.

    Bölmeler her zaman ilk etiketlere göre tabakalanır ve yeniden
    değerlendirilmiş etiketlere aynen uygulanır (makaledeki gibi).
    """
    df_init = load_dataset(dataset_path=INITIAL_CSV)
    df = df_init if kosul == "initial" else load_dataset(dataset_path=REASSESSED_CSV)
    return split_by_sample_id_frozen(df, df_init, seed)


def yukleyiciler(df, num_workers=0):
    """Gri (CNN) ve RGB (omurgalar) yükleyicileri, yazarlarla aynı ayarlar."""
    gri = create_data_loaders(
        df, task="binary", batch_size=BATCH_SIZE, img_size=224, rgb=False,
        augment_level="light", use_weighted_sampler=True, num_workers=num_workers,
    )
    rgb = create_data_loaders(
        df, task="binary", batch_size=BATCH_SIZE, img_size=224, rgb=True,
        augment_level="light", use_weighted_sampler=True, num_workers=num_workers,
    )
    return gri, rgb
