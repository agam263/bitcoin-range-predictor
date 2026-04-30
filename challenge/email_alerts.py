import os
import resend
import time
from datetime import datetime, timezone
from predictor import predict_range
from data_fetcher import fetch_btc_data

RESEND_API_KEY = os.environ.get("RESEND_API_KEY")
RECEIVER_EMAIL = os.environ.get("ALERT_RECEIVER_EMAIL")

def send_email(subject, body):
    if not RESEND_API_KEY or not RECEIVER_EMAIL:
        print("Resend API Key or receiver missing. Cannot send email.")
        return

    resend.api_key = RESEND_API_KEY

    try:
        response = resend.Emails.send({
            "from": "onboarding@resend.dev",
            "to": RECEIVER_EMAIL,
            "subject": subject,
            "text": body
        })
        print(f"Email sent successfully to {RECEIVER_EMAIL}: {response}")
    except Exception as e:
        print(f"Failed to send email via Resend: {e}")

def run_alerts():
    if not RESEND_API_KEY or not RECEIVER_EMAIL:
        print("Warning: RESEND_API_KEY or ALERT_RECEIVER_EMAIL not set. Running loop but won't send emails.")
        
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
                
                subject = "📈 Hourly BTC Forecast Update"
                body = (f"BTC Prediction Update\n\n"
                        f"Current Price: ${pred['current']:,.2f}\n"
                        f"Predicted 95% Range: ${active_lower:,.2f} — ${active_upper:,.2f}\n\n"
                        f"Generated at: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
                
                print(f"[{now.isoformat()}] Sending hourly email update via Resend...")
                send_email(subject, body)
                    
                last_predicted_hour = current_hour
                
            # Intrahour check for breakouts
            elif active_lower is not None and active_upper is not None:
                if current_price < active_lower or current_price > active_upper:
                    subject = "🚨 ALERT: BTC Broke Prediction Range!"
                    body = (f"URGENT ALERT\n\n"
                            f"BTC price has broken outside the predicted confidence interval.\n"
                            f"Current Price: ${current_price:,.2f}\n"
                            f"Predicted Range: ${active_lower:,.2f} — ${active_upper:,.2f}\n\n"
                            f"Time of Breakout: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}")
                    
                    print(f"[{now.isoformat()}] Sending breakout email alert via Resend...")
                    send_email(subject, body)
                    
                    # Prevent spam by clearing bounds until next hour
                    active_lower = None
                    active_upper = None
                    
        except Exception as e:
            print(f"Error in email alert loop: {e}")
            
        # Check every 60 seconds
        time.sleep(60)

if __name__ == "__main__":
    print("Starting Resend Email Alerts Service...")
    run_alerts()
