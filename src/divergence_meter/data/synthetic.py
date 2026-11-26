from __future__ import annotations

import argparse
import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from divergence_meter.constants import DATA_DIR, DEFAULT_SEED
from divergence_meter.data.text import detect_script
from divergence_meter.utils import sha256_file, write_json


@dataclass(frozen=True)
class Scenario:
    category: str
    label: str
    openings: tuple[str, ...]
    bodies: tuple[str, ...]
    actions: tuple[str, ...]


SCAM_SCENARIOS = (
    Scenario("fake_bank_payment", "scam", ("DIQQAT", "Bank xavfsizlik bo'limi", "Hurmatli mijoz"), ("kartangiz vaqtincha bloklandi", "hisobingizda shubhali to'lov bor", "karta ma'lumotlari yangilanishi kerak"), ("havolada tasdiqlang: {url}", "SMS kodni operatorga yuboring", "darhol {phone} ga qo'ng'iroq qiling")),
    Scenario("otp_theft", "scam", ("Operator", "Texnik yordam", "Telegram himoyasi"), ("akkauntni tekshirish uchun kod keldi", "tasdiqlash kodi muddati tugayapti", "profilingiz boshqa qurilmadan ochildi"), ("kodni shu yerga yozing", "OTP ni menga yuboring", "6 xonali kodni ayting")),
    Scenario("phishing_link", "scam", ("Muhim xabar", "Ogohlantirish", "Security alert"), ("profilingiz cheklanadi", "qarzdorlik aniqlandi", "shaxsni tasdiqlash zarur"), ("kirib tekshiring {url}", "login qiling: {url}", "24 soatda havolani oching {url}")),
    Scenario("fake_job", "scam", ("Masofaviy ish", "Vakansiya", "HR manager"), ("kuniga {amount} so'm daromad", "tajriba shart emas", "uydan turib oson ish"), ("boshlash uchun depozit to'lang", "ro'yxatdan o'ting {url}", "karta raqamingizni yuboring")),
    Scenario("investment_fraud", "scam", ("Yopiq investorlar klubi", "100% kafolat", "Eksklyuziv imkoniyat"), ("sarmoya bir haftada uch baravar bo'ladi", "zararsiz daromad tizimi", "foyda har kuni hisoblanadi"), ("hozir {amount} so'm o'tkazing", "joy band qiling {url}", "admin: {handle}")),
    Scenario("crypto_scam", "scam", ("Crypto signal", "USDT bonus", "Bitcoin aksiya"), ("tokeningizni ikki baravar qilamiz", "hamyon verifikatsiyasi kerak", "airdrop faqat bugun"), ("seed phrase ni yuboring", "walletni ulang {url}", "USDT ni {card} ga o'tkazing")),
    Scenario("fake_loan", "scam", ("Tez kredit", "Kredit tasdiqlandi", "Foizsiz qarz"), ("hujjatsiz {amount} so'mgacha", "kredit tarixisiz pul", "faqat pasport bilan qarz"), ("komissiyani oldindan to'lang", "ariza: {url}", "menejerga yozing {handle}")),
    Scenario("fake_prize", "scam", ("TABRIKLAYMIZ", "Siz g'olibsiz", "Mega sovrin"), ("telefon yutdingiz", "lotereyada {amount} so'm chiqdi", "tasodifiy g'olib bo'ldingiz"), ("yetkazish haqini o'tkazing", "sovrinni oling {url}", "karta va CVV ni yuboring")),
    Scenario("fake_delivery", "scam", ("Kuryer xizmati", "Posilka markazi", "Delivery notice"), ("jo'natmangiz bojxonada qoldi", "manzil noto'g'ri ko'rsatilgan", "posilka qaytariladi"), ("{amount} so'm to'lang {url}", "manzilni tasdiqlang {url}", "karta bilan to'lang")),
    Scenario("telegram_account", "scam", ("Telegram admin", "Support Bot", "Akkaunt nazorati"), ("profilingiz shikoyat qilindi", "premium sovg'a tayyor", "sessiya bloklanadi"), ("QR orqali kiring {url}", "kodni adminga yuboring", "akkauntni oching {url}")),
    Scenario("marketplace_fraud", "scam", ("E'lon bo'yicha yozdim", "Tovaringizni olaman", "Xaridor"), ("kuryer orqali pul yubordim", "to'lov rezerv qilindi", "yetkazishni men rasmiylashtirdim"), ("pulni olish uchun {url}", "karta balansini kiriting", "bank kodini ayting")),
    Scenario("fake_support", "scam", ("Payme support", "Click yordam", "Bank operatori"), ("tranzaksiya muzlatilgan", "refund ochildi", "hamyoningiz tekshirilmoqda"), ("ekranni ulash dasturini o'rnating", "PIN va kodni yuboring", "havola: {url}")),
    Scenario("money_transfer", "scam", ("Shoshilinch", "Men yangi raqamdaman", "Iltimos yordam"), ("hozir pul kerak", "kartam ishlamayapti", "kasalxonaga to'lov qilaman"), ("{card} ga {amount} o'tkazib tur", "hech kimga aytma", "chekni yubor")),
    Scenario("identity_theft", "scam", ("Davlat xizmatlari", "Soliq tekshiruvi", "Mobil operator"), ("JShShIR tasdiqlanishi kerak", "SIM karta qayta ro'yxatdan o'tadi", "profil ma'lumoti eskirgan"), ("pasport rasmini yuboring", "selfie va hujjatni jo'nating", "anketani to'ldiring {url}")),
)

LEGIT_SCENARIOS = (
    Scenario("banking", "legit", ("Salom", "Assalomu alaykum", "Bankdan xabar keldi"), ("kartadan to'lov o'tdimi", "pul o'tkazmasi ko'rinyaptimi", "bank ilovasini yangiladingmi"), ("kechqurun tekshirib ayt", "rasmiy ilovadan ko'r", "operatorga o'zing qo'ng'iroq qil")),
    Scenario("otp_discussion", "legit", ("Aka", "Onajon", "Eslatma"), ("OTP kodni hech kimga bermang", "bank kodi shaxsiy bo'ladi", "tasdiqlash kodi menga kelmadi"), ("rasmiy supportga murojaat qil", "kodni o'zing kirit", "qayta yuborishni bos")),
    Scenario("delivery", "legit", ("Kuryer", "Buyurtma haqida", "Salom"), ("posilka ertaga keladi", "buyurtma yo'lda", "manzilni topolmadim"), ("uyda bo'lasizmi", "eshik oldida kutaman", "ilovadagi raqamga qo'ng'iroq qiling")),
    Scenario("job", "legit", ("HR bo'limi", "Vakansiya bo'yicha", "Intervyu"), ("suhbat dushanba kuni", "CV qabul qilindi", "ofis manzili yuborildi"), ("savollaringiz bo'lsa yozing", "hech qanday oldindan to'lov yo'q", "rasmiy saytdan tekshiring")),
    Scenario("shopping", "legit", ("Salom", "Do'kon", "Buyurtmangiz"), ("mahsulot tayyor", "chegirma haftaning oxirigacha", "o'lcham qolgan"), ("olib ketishingiz mumkin", "narxi {amount} so'm", "katalog: {url}")),
    Scenario("investment", "legit", ("Broker eslatmasi", "Moliyaviy savodxonlik", "Do'stim"), ("investitsiyada zarar xavfi bor", "daromad kafolatlanmaydi", "kripto narxi o'zgaruvchan"), ("shartlarni o'qing", "faqat rasmiy platformadan foydalaning", "maslahatchi bilan gaplashing")),
    Scenario("transfer", "legit", ("Salom", "Hisob-kitob", "Ijara uchun"), ("kechagi pul yetib bordimi", "chekni guruhga tashladim", "oylik to'lovni o'tkazdim"), ("qabul qilganingizni yozing", "summa {amount} so'm", "rahmat")),
    Scenario("promotion", "legit", ("Aksiya", "Doimiy mijozlarga", "Yangilik"), ("bugun 20% chegirma", "yangi filial ochildi", "bonus ballar beriladi"), ("shartlar rasmiy saytda {url}", "obunani bekor qilish mumkin", "taklif ixtiyoriy")),
    Scenario("everyday", "legit", ("Salom", "Qayerdasan", "Guruhdagilar"), ("bugun dars bormi", "kechqurun futbol o'ynaymiz", "non olib kelishni unutma"), ("javob yoz", "soat yettida ko'rishamiz", "rahmat 🙂")),
    Scenario("business", "legit", ("Assalomu alaykum", "Hamkasblar", "Mijoz so'radi"), ("hisobot tayyor bo'ldi", "shartnoma nusxasi yuborildi", "uchrashuv vaqti o'zgardi"), ("emailni tekshiring", "savollarni yozib qoldiring", "ertaga muhokama qilamiz")),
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
        text = rng.choice(RUSSIAN_SCAM if scenario.label == "scam" else RUSSIAN_LEGIT).format(
            url=rng.choice(URLS), phone=rng.choice(PHONES), amount=rng.choice(AMOUNTS), handle=rng.choice(HANDLES)
        )
    return _perturb(text, rng, style), template_id


def generate_synthetic(count: int = 5000, seed: int = DEFAULT_SEED) -> pd.DataFrame:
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
        fingerprint = hashlib.sha1(text.casefold().encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        rows.append(
            {
                "id": f"syn-{seed}-{len(rows):05d}",
                "text_raw": text,
                "label": scenario.label,
                "scam_type": scenario.category if scenario.label == "scam" else "",
                "category": scenario.category,
                "source": "synthetic_programmatic",
                "script": detect_script(text),
                "template_id": template_id,
                "orig_label": "",
                "label_status": "synthetic_rule",
            }
        )
    frame = pd.DataFrame(rows)
    if frame["text_raw"].str.len().lt(8).any() or frame["text_raw"].duplicated().any():
        raise AssertionError("Synthetic batch validation failed")
    return frame


def save_synthetic(output: Path, count: int = 5000, seed: int = DEFAULT_SEED) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_synthetic(count=count, seed=seed)
    frame.to_csv(output, index=False)
    batch_validation = []
    for start in range(0, len(frame), 500):
        batch = frame.iloc[start : start + 500]
        batch_validation.append(
            {
                "start": start,
                "rows": len(batch),
                "empty_texts": int(batch["text_raw"].str.strip().eq("").sum()),
                "duplicate_texts": int(batch["text_raw"].duplicated().sum()),
                "labels": batch["label"].value_counts().to_dict(),
                "valid": bool(batch["text_raw"].str.strip().ne("").all() and not batch["text_raw"].duplicated().any()),
            }
        )
    if not all(batch["valid"] for batch in batch_validation):
        raise AssertionError("One or more synthetic generation batches failed validation")
    write_json(
        {
            "rows": len(frame),
            "seed": seed,
            "label_counts": frame["label"].value_counts().to_dict(),
            "category_counts": frame["category"].value_counts().to_dict(),
            "script_counts": frame["script"].value_counts().to_dict(),
            "generator": "deterministic programmatic grammar; no LLM/API",
            "batch_validation": batch_validation,
            "sha256": sha256_file(output),
        },
        output.with_suffix(".manifest.json"),
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible multilingual synthetic messages")
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "generated" / "synthetic_messages.csv")
    args = parser.parse_args()
    print(save_synthetic(args.output, args.count, args.seed))


if __name__ == "__main__":
    main()
