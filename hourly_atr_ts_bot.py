"""
Saatlik ATR Trailing Stoploss (ceyhun) taraması.

Her saat başı mum kapandığında WATCHLIST'teki hisselerin 1H grafikte YEŞİL
(close > TS) olup olmadığına bakar ve yeşil olanları tek bir Telegram
mesajında gönderir. Hiçbir hisse yeşil değilse mesaj gönderilmez.

TS formülü TradingView'deki Pine Script ile birebir aynıdır:
    TS = ta.cum(1) < 16 ? close : ta.highest(high - Mult * ta.atr(Atr), Hhv)
    Yeşil: close > TS | Kırmızı: close < TS

TradingView'in uzatılmış seans (ETH) 1H mumları saat başına hizalıdır
(04:00, 05:00, ... 19:00 ET). Yahoo'nun 1h verisi ise normal seansta :30'a
kaydığı için (09:30, 10:30 ...) mumlar TradingView ile uyuşmaz. Bu yüzden
30 dakikalık veri çekilip TradingView gibi 1 saatlik mumlara birleştirilir.
"""
import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import schedule
import yfinance as yf

# Hisse listesi tek yerde tutulur: hourly_ut_bot.py içindeki WATCHLIST
from hourly_ut_bot import WATCHLIST

# ==========================================
# AYARLAR
# ==========================================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
STATE_FILE = os.environ.get("ATR_TS_STATE_FILE", "state/atr-ts-1h.json")

# Pine Script Inputs sekmesiyle birebir aynı
ATR_PERIOD = 5        # Atr Period
HHV_PERIOD = 10       # HHV Period
MULTIPLIER = 2.5      # Multiplier
WARMUP_BARS = 15      # ta.cum(1) < 16 -> ilk 15 mumda TS = close

# True: pre/post market dahil (TradingView ETH), False: sadece normal seans (RTH)
PREPOST = True

SOURCE_INTERVAL = "30m"   # 1H mumlar bundan üretilir
SOURCE_PERIOD = "60d"     # yfinance 30m veride en fazla ~60 güne izin verir
MARKET_TZ = "America/New_York"
RTH_CLOSE = pd.Timedelta(hours=16)   # RTH son mumu 15:30–16:00 (30 dk)

# Mum kapandıktan sonra bu süreden geç kalan bildirim gönderilmez
# (GitHub cron gecikirse eski mumun listesi yanlış saatte gelmesin).
MAX_ALERT_AGE = pd.Timedelta(minutes=50)

MAX_STATE_ENTRIES = 500

sent_candles = {}


# ==========================================
# DURUM DOSYASI (aynı mum için tekrar gönderimi engeller)
# ==========================================
def load_state():
    global sent_candles
    if not STATE_FILE or not os.path.exists(STATE_FILE):
        return
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            sent_candles = {k: str(v) for k, v in json.load(f).items()}
    except (json.JSONDecodeError, OSError) as e:
        print(f"Uyarı: Durum dosyası okunamadı: {e}")


def save_state():
    global sent_candles
    if not STATE_FILE:
        return
    try:
        if len(sent_candles) > MAX_STATE_ENTRIES:
            sent_candles = dict(list(sent_candles.items())[-MAX_STATE_ENTRIES:])
        os.makedirs(os.path.dirname(STATE_FILE) or ".", exist_ok=True)
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(sent_candles, f, indent=2)
    except OSError as e:
        print(f"Uyarı: Durum dosyası yazılamadı: {e}")


# ==========================================
# VERİ: 30m -> TradingView uyumlu 1H mumlar
# ==========================================
def to_hourly(df_30m, prepost=PREPOST):
    """30 dakikalık mumları TradingView'in 1H mumlarına birleştirir."""
    if df_30m.empty:
        return df_30m

    df = df_30m.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(MARKET_TZ)

    # ETH: saat başı (04:00, 05:00 ...). RTH: seans açılışına hizalı (09:30, 10:30 ...).
    offset = "0min" if prepost else "30min"
    hourly = df.resample("1h", offset=offset).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    })
    return hourly.dropna(subset=["Open", "High", "Low", "Close"])


def bar_end(bar_start, prepost=PREPOST):
    """1H mumun kapanış anı (RTH'de son mum 16:00'da biter)."""
    end = bar_start + pd.Timedelta(hours=1)
    if not prepost:
        end = min(end, bar_start.normalize() + RTH_CLOSE)
    return end


def fetch_hourly(symbol):
    df = yf.Ticker(symbol).history(period=SOURCE_PERIOD, interval=SOURCE_INTERVAL, prepost=PREPOST)
    if df.empty:
        # Yahoo 60 günü bazen reddeder; daha kısa periyot da göstergeye yeter.
        df = yf.Ticker(symbol).history(period="30d", interval=SOURCE_INTERVAL, prepost=PREPOST)
    return to_hourly(df)


# ==========================================
# ATR TRAILING STOPLOSS (Pine Script ile birebir)
# ==========================================
def pine_rma(values, length):
    """ta.rma: ilk değer SMA ile başlar, sonra Wilder yumuşatması."""
    out = np.full(len(values), np.nan)
    if len(values) < length:
        return out
    alpha = 1.0 / length
    out[length - 1] = values[:length].mean()
    for i in range(length, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def calculate_atr_ts(df, atr_period=ATR_PERIOD, hhv_period=HHV_PERIOD, mult=MULTIPLIER):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    prev_close = close.shift(1)

    # ta.tr(true): ilk mumda high - low
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = pd.Series(pine_rma(tr.to_numpy(dtype=float), atr_period), index=df.index)

    hhv = (high - mult * atr).rolling(hhv_period, min_periods=hhv_period).max()
    ts = hhv.copy()
    ts.iloc[:WARMUP_BARS] = close.iloc[:WARMUP_BARS]

    out = df.copy()
    out["ATR"] = atr
    out["TS"] = ts
    # 1 = yeşil, -1 = kırmızı, 0 = nötr (Pine'daki renklerle aynı)
    out["State"] = np.where(close > ts, 1, np.where(close < ts, -1, 0))
    return out


# ==========================================
# ZAMAN YARDIMCILARI
# ==========================================
def fmt_candle(bar_start):
    start = bar_start.tz_convert("Europe/Istanbul")
    end = bar_end(bar_start).tz_convert("Europe/Istanbul")
    return f"{start.strftime('%d.%m.%Y %H:%M')}–{end.strftime('%H:%M')} TSİ"


def candle_key(bar_start):
    return "ATRTS_1H_" + bar_start.tz_convert(MARKET_TZ).strftime("%Y%m%d_%H%M")


def last_closed_bar(df, now_utc):
    """Kapanmış son 1H mumu (başlangıç zamanı, satır, önceki satır) döndürür."""
    for i in range(len(df) - 1, 0, -1):
        start = df.index[i]
        if bar_end(start) <= now_utc:
            return start, df.iloc[i], df.iloc[i - 1]
    return None


# ==========================================
# TELEGRAM
# ==========================================
def build_message(bar_start, greens, total):
    lines = [
        "🟢 <b>ATR TRAILING STOP — 1H YEŞİL HİSSELER</b>",
        "",
        f"🕒 <b>Mum:</b> {fmt_candle(bar_start)}",
        f"📊 <b>Yeşil:</b> {len(greens)}/{total} hisse",
        "",
    ]
    for g in sorted(greens, key=lambda x: x["dist"], reverse=True):
        new_tag = " 🆕" if g["new"] else ""
        lines.append(
            f"▲ <b>#{g['symbol']}</b>{new_tag}  ${g['close']:,.2f} | "
            f"TS ${g['ts']:,.2f} | +{g['dist']:.2f}%"
        )
    lines += [
        "",
        f"⚙️ ATR={ATR_PERIOD} | HHV={HHV_PERIOD} | Mult={MULTIPLIER} | "
        f"{'ETH (pre/post dahil)' if PREPOST else 'RTH'}",
        "🆕 = bu mumda yeşile döndü",
    ]
    return "\n".join(lines)


def send_telegram(text):
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("Telegram yapılandırılmamış (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID).")
        return False
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"},
            timeout=15,
        )
        if r.status_code == 200:
            return True
        print(f"Telegram Hatası: {r.text}")
    except Exception as e:
        print(f"Telegram bağlantı hatası: {e}")
    return False


# ==========================================
# TARAMA
# ==========================================
def scan(dry_run=False, force=False):
    now_utc = pd.Timestamp.now(tz="UTC")
    print(f"\n--- ATR TS 1H Taraması ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ---")

    results = []
    for symbol in WATCHLIST:
        try:
            df = fetch_hourly(symbol)
            if len(df) < WARMUP_BARS + 5:
                print(f"• {symbol:7s} -> yetersiz veri")
                continue
            df = calculate_atr_ts(df)
            bar = last_closed_bar(df, now_utc)
            if bar is None:
                continue
            start, row, prev = bar
            state = int(row["State"])
            label = {1: "YEŞİL", -1: "KIRMIZI", 0: "NÖTR"}[state]
            print(f"• {symbol:7s} -> {label:7s} | Mum: {fmt_candle(start)} | "
                  f"Fiyat: {row['Close']:8.2f} | TS: {row['TS']:8.2f}")
            results.append({
                "symbol": symbol,
                "start": start,
                "green": state == 1,
                "new": state == 1 and int(prev["State"]) != 1,
                "close": float(row["Close"]),
                "ts": float(row["TS"]),
                "dist": (float(row["Close"]) / float(row["TS"]) - 1) * 100,
            })
        except Exception as e:
            print(f"Hata [{symbol}]: {e}")

    if not results:
        print("Değerlendirilecek veri yok.")
        return

    # Tüm hisseler için ortak hedef: en son kapanan 1H mum
    target = max(r["start"] for r in results)
    age = now_utc - bar_end(target).tz_convert("UTC")
    key = candle_key(target)

    if not force:
        if age > MAX_ALERT_AGE:
            print(f"⏭ Son mum ({fmt_candle(target)}) {int(age.total_seconds() // 60)} dk önce kapanmış; "
                  f"seans dışı veya gecikmiş çalışma, gönderim yok.")
            return
        if key in sent_candles:
            print(f"✓ {fmt_candle(target)} mumu zaten işlendi.")
            return

    greens = [r for r in results if r["start"] == target and r["green"]]

    if not greens:
        print(f"Yeşil hisse yok ({fmt_candle(target)}), mesaj gönderilmedi.")
        if not dry_run:
            sent_candles[key] = "no_green"
            save_state()
        return

    message = build_message(target, greens, len(WATCHLIST))
    if dry_run:
        print("\n[DRY RUN] Gönderilecek mesaj:\n" + message)
        return

    if send_telegram(message):
        print(f"📨 Gönderildi: {', '.join(g['symbol'] for g in greens)}")
        sent_candles[key] = "sent"
        save_state()
    # Gönderim başarısızsa kayıt yapılmaz; 15 dk sonraki çalışma tekrar dener.


def run(once=False, dry_run=False, force=False):
    print(f"🤖 ATR Trailing Stop 1H Tarayıcısı | Takip: {', '.join(WATCHLIST)} | PREPOST={PREPOST}")
    load_state()
    scan(dry_run=dry_run, force=force)

    if once:
        return

    # Mum kapanışından birkaç dk sonra; cron/veri gecikmesine karşı çeyrek saatte bir.
    for minute in (":08", ":23", ":38", ":53"):
        schedule.every().hour.at(minute).do(scan, dry_run=dry_run)
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="1H ATR Trailing Stop - yeşil hisseleri Telegram'a gönderir")
    parser.add_argument("--once", action="store_true", help="Tek tarama yap ve çık (GitHub Actions için)")
    parser.add_argument("--dry-run", action="store_true", help="Telegram'a göndermeden mesajı ekrana yaz")
    parser.add_argument("--force", action="store_true",
                        help="Zaman/tekrar kontrolünü atla, son kapanmış mumu hemen gönder (test için)")
    args = parser.parse_args()
    run(once=args.once, dry_run=args.dry_run, force=args.force)
