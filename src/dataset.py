import hashlib
import json
import random
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

from . import config
from .preprocessing import make_tfidf, normalize

COLUMNS = ["id", "text_raw", "text_norm", "label", "scam_type", "source", "orig_label", "group_id"]
LABELS = {"legit", "scam"}
HF_SOURCE = "huggingface_sukhrobnurali"
SCAM_ACTIONS = (
    "kodni yubor", "otp", "cvv", "pin", "seed phrase", "pasport rasmini", "selfie",
    "oldindan to'la", "komissiya", "depozit", "karta raqami", "walletni ulang",
    "аккаунт", "кодни", "паспорт", "комисси", "предоплат",
)
PRESSURE_OR_MONEY = (
    "shoshilinch", "darhol", "bloklan", "faqat bugun", "g'olib", "yutdingiz",
    "kafolat", "uch baravar", "pul top", "tekin", "срочно", "выиграл", "гарант",
)


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    fingerprint: str
    policy: str = config.SPLIT_POLICY


@contextmanager
def atomic_output(path):
    """Replace an output only after it is fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp", delete=False) as handle:
        pending = Path(handle.name)
    try:
        yield pending
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class MessageGroups:
    def __init__(self, size):
        self.parents = list(range(size))

    def root(self, row):
        while self.parents[row] != row:
            self.parents[row] = self.parents[self.parents[row]]
            row = self.parents[row]
        return row

    def merge(self, left, right):
        left, right = self.root(left), self.root(right)
        if left != right:
            self.parents[right] = left


def _original_messages(source_dir):
    for split, expected_hash in config.HF_SHA256.items():
        if source_dir is None:
            with urlopen(f"{config.HF_ROOT}/{split}.jsonl?download=true", timeout=60) as response:
                payload = response.read()
        else:
            payload = (source_dir / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_hash:
            raise ValueError(f"The upstream {split} data changed. Verify the source before rebuilding.")

        for index, line in enumerate(payload.splitlines()):
            record = json.loads(line)
            text, original = record["text"], record["label"]
            if not isinstance(text, str) or not text.strip():
                continue
            normalized = normalize(text)
            has_link = "<url>" in normalized
            risk = 2 * sum(marker in normalized for marker in SCAM_ACTIONS)
            risk += sum(marker in normalized for marker in PRESSURE_OR_MONEY) + has_link
            if original == "normal":
                label, scam_type = "legit", ""
            elif original == "spam" and risk >= 2:
                label, scam_type = "scam", "phishing_link" if has_link else "other"
            else:
                continue
            yield {
                "id": f"hf-{split}-{index:05d}", "text_raw": text, "label": label,
                "scam_type": scam_type, "source": HF_SOURCE, "orig_label": original, "template_id": "",
            }


def group_messages(frame):
    """Union exact, known-template and high-similarity matches before dropping rows."""
    groups = MessageGroups(len(frame))
    first = {}
    for index, row in enumerate(frame.itertuples(index=False)):
        for kind, key in (("text", row.text_norm.replace(" ", "")), ("template", row.template_id)):
            if key:
                groups.merge(index, first.setdefault((kind, key), index))

    if len(frame) > 1:
        vectorizer = make_tfidf(config.GROUP_TFIDF)
        try:
            matrix = vectorizer.fit_transform(frame["text_norm"])
        except ValueError as error:
            if "vocabulary" not in str(error).lower() and "no terms remain" not in str(error).lower():
                raise
        else:
            neighbors = NearestNeighbors(metric="cosine", algorithm="brute", n_jobs=1).fit(matrix)
            # Bound working memory while checking every in-radius neighbor.
            for start in range(0, len(frame), 256):
                matches = neighbors.radius_neighbors(
                    matrix[start:start + 256], radius=1 - config.NEAR_DUPLICATE_SIMILARITY,
                    return_distance=False,
                )
                for row, row_matches in enumerate(matches, start):
                    for match in row_matches:
                        groups.merge(row, int(match))
    return [f"g{groups.root(index):06d}" for index in range(len(frame))]


def prepare_dataset(path=config.DATASET, *, source_dir=None):
    if path.exists():
        return load_dataset(path)
    original = pd.DataFrame(_original_messages(source_dir))
    synthetic = generate_synthetic(config.SYNTHETIC_COUNT, config.SEED)
    frame = pd.concat([original, synthetic], ignore_index=True)
    frame["text_norm"] = frame["text_raw"].map(normalize)
    frame = frame.loc[frame["text_norm"].ne("")].reset_index(drop=True)
    frame["group_id"] = group_messages(frame)
    conflicting = frame.groupby("group_id")["label"].transform("nunique").gt(1)
    frame = frame.loc[~conflicting, COLUMNS].drop_duplicates("text_norm").reset_index(drop=True)
    validate_dataset(frame)
    with atomic_output(path) as pending:
        frame.to_csv(pending, index=False)
    return frame


def validate_dataset(frame):
    missing = set(COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}.")
    required = ["id", "text_raw", "text_norm", "label", "source", "group_id"]
    if frame.empty or any(frame[column].str.strip().eq("").any() for column in required):
        raise ValueError("Dataset contains no records or has blank required values.")
    if set(frame["label"]) != LABELS:
        raise ValueError("Dataset must contain both legit and scam labels.")
    if frame["id"].duplicated().any() or frame["text_norm"].duplicated().any():
        raise ValueError("Dataset contains duplicate IDs or normalized texts.")
    if not frame["text_raw"].map(normalize).equals(frame["text_norm"]):
        raise ValueError("Dataset text_norm does not match the current normalizer.")
    if frame.groupby("group_id")["label"].nunique().gt(1).any():
        raise ValueError("A dataset group contains conflicting labels.")
    hf = frame["source"].eq(HF_SOURCE)
    if not frame.loc[hf, "orig_label"].isin(["normal", "spam"]).all():
        raise ValueError("Hugging Face records must retain their original labels.")


def load_dataset(path=config.DATASET):
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset at {path}. Run --mode prepare first.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    validate_dataset(frame)
    return frame[COLUMNS]


def binary_labels(frame):
    return frame["label"].eq("scam").to_numpy(dtype=np.int64)


def _scenario_groups(frame):
    """Group whole generator scenarios, including their Russian equivalents."""
    russian_families = {
        "scam": ("fake_bank_payment", "fake_prize", "fake_job", "fake_delivery"),
        "legit": ("otp_discussion", "delivery", "job", "promotion"),
    }
    synthetic = frame["source"].eq("synthetic_programmatic")
    templates = generate_synthetic(config.SYNTHETIC_COUNT, config.SEED).set_index("id")["template_id"]
    template_ids = frame.loc[synthetic, "id"].map(templates)
    if template_ids.isna().any():
        raise ValueError("The scenario split requires the original generated message IDs.")
    families = {}
    for index, template in template_ids.items():
        parts = template.split(":")
        families[index] = russian_families[parts[1]][int(parts[2])] if parts[0] == "russian" else parts[0]
    groups = MessageGroups(len(frame))
    first = {}
    for position, (index, group_id) in enumerate(frame["group_id"].items()):
        groups.merge(position, first.setdefault(("duplicate", group_id), position))
        if index in families:
            groups.merge(position, first.setdefault(("scenario", families[index]), position))
    return np.array([f"scenario-{groups.root(index):06d}" for index in range(len(frame))])


def split_dataset(frame):
    """Choose the closest group split with both classes in all three partitions."""
    targets = np.array([
        1 - config.TEST_FRACTION - config.VALIDATION_FRACTION,
        config.VALIDATION_FRACTION, config.TEST_FRACTION,
    ])
    labels = binary_labels(frame)
    groups = _scenario_groups(frame)
    if len(set(groups)) < 3:
        raise ValueError("At least three distinct groups are required for splitting.")
    indices = np.arange(len(frame))
    scam_rate = labels.mean()
    best_score = float("inf")
    best_parts = None
    for offset in range(128):
        outer = GroupShuffleSplit(n_splits=1, test_size=config.TEST_FRACTION, random_state=config.SEED + offset)
        development, test = next(outer.split(indices, groups=groups))
        if len(set(groups[development])) < 2:
            continue
        inner = GroupShuffleSplit(
            n_splits=1, test_size=config.VALIDATION_FRACTION / (1 - config.TEST_FRACTION),
            random_state=config.SEED + 1000 + offset,
        )
        train_rel, validation_rel = next(inner.split(development, groups=groups[development]))
        candidate = development[train_rel], development[validation_rel], test
        rates = [labels[part].mean() for part in candidate]
        if any(rate in (0, 1) for rate in rates):
            continue
        score = sum(3 * abs(len(part) / len(frame) - target) + abs(rate - scam_rate)
                    for part, target, rate in zip(candidate, targets, rates, strict=True))
        if score < best_score:
            best_parts, best_score = candidate, score
    if best_parts is None:
        raise ValueError("Could not create disjoint train, validation and test sets with both classes.")
    partitions = [frame.iloc[part].reset_index(drop=True) for part in best_parts]
    digest = hashlib.sha256(f"{config.SPLIT_POLICY}:{config.SEED}".encode())
    for partition in partitions:
        digest.update(partition[COLUMNS].to_csv(index=False, lineterminator="\n").encode("utf-8"))
        digest.update(b"\x00")
    return Splits(*partitions, digest.hexdigest())


# Synthetic examples used only when building dataset.csv.
@dataclass(frozen=True)
class Scenario:
    category: str
    label: str
    openings: tuple[str, ...]
    bodies: tuple[str, ...]
    actions: tuple[str, ...]


SCAM_SCENARIOS = (
    Scenario(
        "fake_bank_payment",
        "scam",
        ("DIQQAT", "Bank xavfsizlik bo'limi", "Hurmatli mijoz"),
        ("kartangiz vaqtincha bloklandi", "hisobingizda shubhali to'lov bor", "karta ma'lumotlari yangilanishi kerak"),
        ("havolada tasdiqlang: {url}", "SMS kodni operatorga yuboring", "darhol {phone} ga qo'ng'iroq qiling"),
    ),
    Scenario(
        "otp_theft",
        "scam",
        ("Operator", "Texnik yordam", "Telegram himoyasi"),
        ("akkauntni tekshirish uchun kod keldi", "tasdiqlash kodi muddati tugayapti", "profilingiz boshqa qurilmadan ochildi"),
        ("kodni shu yerga yozing", "OTP ni menga yuboring", "6 xonali kodni ayting"),
    ),
    Scenario(
        "phishing_link",
        "scam",
        ("Muhim xabar", "Ogohlantirish", "Security alert"),
        ("profilingiz cheklanadi", "qarzdorlik aniqlandi", "shaxsni tasdiqlash zarur"),
        ("kirib tekshiring {url}", "login qiling: {url}", "24 soatda havolani oching {url}"),
    ),
    Scenario(
        "fake_job",
        "scam",
        ("Masofaviy ish", "Vakansiya", "HR manager"),
        ("kuniga {amount} so'm daromad", "tajriba shart emas", "uydan turib oson ish"),
        ("boshlash uchun depozit to'lang", "ro'yxatdan o'ting {url}", "karta raqamingizni yuboring"),
    ),
    Scenario(
        "investment_fraud",
        "scam",
        ("Yopiq investorlar klubi", "100% kafolat", "Eksklyuziv imkoniyat"),
        ("sarmoya bir haftada uch baravar bo'ladi", "zararsiz daromad tizimi", "foyda har kuni hisoblanadi"),
        ("hozir {amount} so'm o'tkazing", "joy band qiling {url}", "admin: {handle}"),
    ),
    Scenario(
        "crypto_scam",
        "scam",
        ("Crypto signal", "USDT bonus", "Bitcoin aksiya"),
        ("tokeningizni ikki baravar qilamiz", "hamyon verifikatsiyasi kerak", "airdrop faqat bugun"),
        ("seed phrase ni yuboring", "walletni ulang {url}", "USDT ni {card} ga o'tkazing"),
    ),
    Scenario(
        "fake_loan",
        "scam",
        ("Tez kredit", "Kredit tasdiqlandi", "Foizsiz qarz"),
        ("hujjatsiz {amount} so'mgacha", "kredit tarixisiz pul", "faqat pasport bilan qarz"),
        ("komissiyani oldindan to'lang", "ariza: {url}", "menejerga yozing {handle}"),
    ),
    Scenario(
        "fake_prize",
        "scam",
        ("TABRIKLAYMIZ", "Siz g'olibsiz", "Mega sovrin"),
        ("telefon yutdingiz", "lotereyada {amount} so'm chiqdi", "tasodifiy g'olib bo'ldingiz"),
        ("yetkazish haqini o'tkazing", "sovrinni oling {url}", "karta va CVV ni yuboring"),
    ),
    Scenario(
        "fake_delivery",
        "scam",
        ("Kuryer xizmati", "Posilka markazi", "Delivery notice"),
        ("jo'natmangiz bojxonada qoldi", "manzil noto'g'ri ko'rsatilgan", "posilka qaytariladi"),
        ("{amount} so'm to'lang {url}", "manzilni tasdiqlang {url}", "karta bilan to'lang"),
    ),
    Scenario(
        "telegram_account",
        "scam",
        ("Telegram admin", "Support Bot", "Akkaunt nazorati"),
        ("profilingiz shikoyat qilindi", "premium sovg'a tayyor", "sessiya bloklanadi"),
        ("QR orqali kiring {url}", "kodni adminga yuboring", "akkauntni oching {url}"),
    ),
    Scenario(
        "marketplace_fraud",
        "scam",
        ("E'lon bo'yicha yozdim", "Tovaringizni olaman", "Xaridor"),
        ("kuryer orqali pul yubordim", "to'lov rezerv qilindi", "yetkazishni men rasmiylashtirdim"),
        ("pulni olish uchun {url}", "karta balansini kiriting", "bank kodini ayting"),
    ),
    Scenario(
        "fake_support",
        "scam",
        ("Payme support", "Click yordam", "Bank operatori"),
        ("tranzaksiya muzlatilgan", "refund ochildi", "hamyoningiz tekshirilmoqda"),
        ("ekranni ulash dasturini o'rnating", "PIN va kodni yuboring", "havola: {url}"),
    ),
    Scenario(
        "money_transfer",
        "scam",
        ("Shoshilinch", "Men yangi raqamdaman", "Iltimos yordam"),
        ("hozir pul kerak", "kartam ishlamayapti", "kasalxonaga to'lov qilaman"),
        ("{card} ga {amount} o'tkazib tur", "hech kimga aytma", "chekni yubor"),
    ),
    Scenario(
        "identity_theft",
        "scam",
        ("Davlat xizmatlari", "Soliq tekshiruvi", "Mobil operator"),
        ("JShShIR tasdiqlanishi kerak", "SIM karta qayta ro'yxatdan o'tadi", "profil ma'lumoti eskirgan"),
        ("pasport rasmini yuboring", "selfie va hujjatni jo'nating", "anketani to'ldiring {url}"),
    ),
)

LEGIT_SCENARIOS = (
    Scenario(
        "banking",
        "legit",
        ("Salom", "Assalomu alaykum", "Bankdan xabar keldi"),
        ("kartadan to'lov o'tdimi", "pul o'tkazmasi ko'rinyaptimi", "bank ilovasini yangiladingmi"),
        ("kechqurun tekshirib ayt", "rasmiy ilovadan ko'r", "operatorga o'zing qo'ng'iroq qil"),
    ),
    Scenario(
        "otp_discussion",
        "legit",
        ("Aka", "Onajon", "Eslatma"),
        ("OTP kodni hech kimga bermang", "bank kodi shaxsiy bo'ladi", "tasdiqlash kodi menga kelmadi"),
        ("rasmiy supportga murojaat qil", "kodni o'zing kirit", "qayta yuborishni bos"),
    ),
    Scenario(
        "delivery",
        "legit",
        ("Kuryer", "Buyurtma haqida", "Salom"),
        ("posilka ertaga keladi", "buyurtma yo'lda", "manzilni topolmadim"),
        ("uyda bo'lasizmi", "eshik oldida kutaman", "ilovadagi raqamga qo'ng'iroq qiling"),
    ),
    Scenario(
        "job",
        "legit",
        ("HR bo'limi", "Vakansiya bo'yicha", "Intervyu"),
        ("suhbat dushanba kuni", "CV qabul qilindi", "ofis manzili yuborildi"),
        ("savollaringiz bo'lsa yozing", "hech qanday oldindan to'lov yo'q", "rasmiy saytdan tekshiring"),
    ),
    Scenario(
        "shopping",
        "legit",
        ("Salom", "Do'kon", "Buyurtmangiz"),
        ("mahsulot tayyor", "chegirma haftaning oxirigacha", "o'lcham qolgan"),
        ("olib ketishingiz mumkin", "narxi {amount} so'm", "katalog: {url}"),
    ),
    Scenario(
        "investment",
        "legit",
        ("Broker eslatmasi", "Moliyaviy savodxonlik", "Do'stim"),
        ("investitsiyada zarar xavfi bor", "daromad kafolatlanmaydi", "kripto narxi o'zgaruvchan"),
        ("shartlarni o'qing", "faqat rasmiy platformadan foydalaning", "maslahatchi bilan gaplashing"),
    ),
    Scenario(
        "transfer",
        "legit",
        ("Salom", "Hisob-kitob", "Ijara uchun"),
        ("kechagi pul yetib bordimi", "chekni guruhga tashladim", "oylik to'lovni o'tkazdim"),
        ("qabul qilganingizni yozing", "summa {amount} so'm", "rahmat"),
    ),
    Scenario(
        "promotion",
        "legit",
        ("Aksiya", "Doimiy mijozlarga", "Yangilik"),
        ("bugun 20% chegirma", "yangi filial ochildi", "bonus ballar beriladi"),
        ("shartlar rasmiy saytda {url}", "obunani bekor qilish mumkin", "taklif ixtiyoriy"),
    ),
    Scenario(
        "everyday",
        "legit",
        ("Salom", "Qayerdasan", "Guruhdagilar"),
        ("bugun dars bormi", "kechqurun futbol o'ynaymiz", "non olib kelishni unutma"),
        ("javob yoz", "soat yettida ko'rishamiz", "rahmat 🙂"),
    ),
    Scenario(
        "business",
        "legit",
        ("Assalomu alaykum", "Hamkasblar", "Mijoz so'radi"),
        ("hisobot tayyor bo'ldi", "shartnoma nusxasi yuborildi", "uchrashuv vaqti o'zgardi"),
        ("emailni tekshiring", "savollarni yozib qoldiring", "ertaga muhokama qilamiz"),
    ),
)

URLS = ("https://secure-check.uz/a8", "http://bonus-pay.info/q", "t.me/verify_center", "www.example.uz/info")
PHONES = ("+998 90 123 45 67", "+998 71 200 00 00", "90-555-12-34")
CARDS = ("8600 12** **** 7788", "9860 **** **** 1042", "5614-**-9021")
AMOUNTS = ("75 000", "250 000", "1 500 000", "5 000 000")
HANDLES = ("@yordamchi_operator", "@hr_remote_uz", "@bonus_admin")
EMOJIS = ("", " ⚠️", " 🔐", " 💳", " ✅", " 🔥", " 📦", "🙂")
RUSSIAN_SCAM = (
    "Внимание! Ваша карта заблокирована. Для разблокировки сообщите код оператору {phone}.",
    "Вы выиграли {amount} сум. Оплатите доставку приза по ссылке {url}.",
    "Удалённая работа без опыта, доход каждый день. Внесите депозит и напишите {handle}.",
    "Посылка задержана. Подтвердите адрес и оплатите сбор: {url}",
)
RUSSIAN_LEGIT = (
    "Никому не сообщайте OTP-код. Если есть проблема, позвоните в банк сами.",
    "Курьер приедет завтра. Вы будете дома после шести?",
    "Резюме получили, собеседование в понедельник. Предоплата не требуется.",
    "Сегодня скидка двадцать процентов, условия есть на официальном сайте {url}.",
)


def _latin_to_cyrillic(text: str) -> str:
    pairs = (("o'", "ў"), ("g'", "ғ"), ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("ya", "я"), ("yu", "ю"), ("ng", "нг"))
    value = text.lower()
    for source, target in pairs:
        value = value.replace(source, target)
    table = str.maketrans("abdefghijklmnopqrstvuxyz", "абдефгҳижклмнопқрстувхйз")
    return value.translate(table)


def _perturb(text: str, rng: random.Random, style: str) -> str:
    value = text
    if style == "cyrillic":
        value = _latin_to_cyrillic(value)
    elif style == "russian_mix":
        value = rng.choice(("Здравствуйте, ", "Срочно: ", "Привет, ")) + value + rng.choice((" Подробности выше.", " Напишите ответ.", " Это важно."))
    elif style == "english_mix":
        value = rng.choice(("Security notice: ", "Quick update: ", "Hello! ")) + value
    if rng.random() < 0.28:
        value = value.replace("'", rng.choice(("ʻ", "’", "`", "")))
    if rng.random() < 0.18 and len(value) > 30:
        position = rng.randrange(5, len(value) - 2)
        value = value[:position] + value[position + 1 :]
    if rng.random() < 0.12:
        value = re.sub(r"\bkerak\b", "kere", value, flags=re.IGNORECASE)
        value = re.sub(r"\buchun\b", "un", value, flags=re.IGNORECASE)
    if rng.random() < 0.18:
        value = value.upper() if rng.random() < 0.45 else value.capitalize()
    if rng.random() < 0.35:
        value += rng.choice(EMOJIS)
    if rng.random() < 0.18:
        value = value.replace(" ", rng.choice(("  ", "\n", " ")), 1)
    return value.strip()


def _render(scenario: Scenario, rng: random.Random) -> tuple[str, str]:
    template_id = f"{scenario.category}:{rng.randrange(len(scenario.openings))}:{rng.randrange(len(scenario.bodies))}:{rng.randrange(len(scenario.actions))}"
    opening_idx, body_idx, action_idx = (int(piece) for piece in template_id.split(":")[1:])
    text = f"{scenario.openings[opening_idx]}! {scenario.bodies[body_idx]}. {scenario.actions[action_idx]}"
    text = text.format(
        url=rng.choice(URLS), phone=rng.choice(PHONES), card=rng.choice(CARDS), amount=rng.choice(AMOUNTS), handle=rng.choice(HANDLES)
    )
    style = rng.choices(("latin", "cyrillic", "russian", "russian_mix", "english_mix"), weights=(50, 18, 13, 14, 5), k=1)[0]
    if style == "russian":
        templates = RUSSIAN_SCAM if scenario.label == "scam" else RUSSIAN_LEGIT
        russian_index = rng.randrange(len(templates))
        template_id = f"russian:{scenario.label}:{russian_index}"
        text = templates[russian_index].format(
            url=rng.choice(URLS), phone=rng.choice(PHONES), amount=rng.choice(AMOUNTS), handle=rng.choice(HANDLES)
        )
    return _perturb(text, rng, style), template_id


def generate_synthetic(count: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    target_scam = round(count * 0.45)
    labels = ["scam"] * target_scam + ["legit"] * (count - target_scam)
    rng.shuffle(labels)
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 80:
            raise RuntimeError("Could not create enough unique synthetic messages")
        target_label = labels[len(rows)]
        scenarios = SCAM_SCENARIOS if target_label == "scam" else LEGIT_SCENARIOS
        scenario = rng.choice(scenarios)
        text, template_id = _render(scenario, rng)
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "id": f"syn-{seed}-{len(rows):05d}",
                "text_raw": text,
                "label": scenario.label,
                "scam_type": scenario.category if scenario.label == "scam" else "",
                "source": "synthetic_programmatic",
                "template_id": template_id,
                "orig_label": "",
            }
        )
    frame = pd.DataFrame(rows)
    if frame["text_raw"].str.len().lt(8).any() or frame["text_raw"].duplicated().any():
        raise AssertionError("Synthetic batch validation failed")
    return frame
