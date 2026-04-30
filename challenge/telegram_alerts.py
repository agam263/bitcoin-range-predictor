import os
import asyncio
from datetime import datetime, timezone
from telegram import Bot
from predictor import predict_range
from data_fetcher import fetch_btc_data

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

async def send_message(bot, text):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing. Cannot send message.")
        return
    try:
        await bot.send_message(chat_id=CHAT_ID, text=text)
    except Exception as e:
        print(f"Failed to send telegram message: {e}")

async def run_alerts():
    if not BOT_TOKEN or not CHAT_ID:
        print("Warning: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set. Running loop but won't send.")
        
    bot = Bot(token=BOT_TOKEN) if BOT_TOKEN else None
    
    last_predicted_hour = None
    active_lower = None
    active_upper = None
    
    while True:
        try:
            now = datetime.now(timezone.utc)
            current_hour = now.hour
            
            # Fetch latest data
            df = fetch_btc_data()
            closes = df["close"].values
            volumes = df["volume"].values
            current_price = closes[-1]
            
            # Hourly prediction
            if last_predicted_hour != current_hour:
                pred = predict_range(closes, volumes=volumes, use_funding=True)
                active_lower = pred["lower"]
                active_upper = pred["upper"]
                
                msg = (f"📈 BTC Prediction Update\n"
                       f"Current Price: ${pred['current']:,.2f}\n"
                       f"Range: ${active_lower:,.2f} — ${active_upper:,.2f}")
                
                print(f"[{now.isoformat()}] Sending hourly update...")
                if bot:
                    await send_message(bot, msg)
                    
                last_predicted_hour = current_hour
                
            # Intrahour check for breakouts
            elif active_lower is not None and active_upper is not None:
                if current_price < active_lower or current_price > active_upper:
                    msg = (f"🚨 ALERT: BTC broke prediction range!\n"
                           f"Current Price: ${current_price:,.2f}\n"
                           f"Predicted Range: ${active_lower:,.2f} — ${active_upper:,.2f}")
                    
                    print(f"[{now.isoformat()}] Sending breakout alert...")
                    if bot:
                        await send_message(bot, msg)
                    
                    # Prevent spam by clearing bounds until next hour
                    active_lower = None
                    active_upper = None
                    
        except Exception as e:
            print(f"Error in alert loop: {e}")
            
        # Check every 60 seconds
        await asyncio.sleep(60)

if __name__ == "__main__":
    print("Starting Telegram Alerts Service...")
    asyncio.run(run_alerts())
